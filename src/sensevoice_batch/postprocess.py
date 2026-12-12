from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

SPACE_CLEANUP_PATTERN = (
    r"(?<=[\u3400-\u9fff])[ \t]+"
    r"(?=[\u3400-\u9fff])"
)


@dataclass(frozen=True)
class ReplacementRule:
    pattern: str
    replacement: str
    regex: bool = False

    def apply(self, text: str) -> str:
        if self.regex:
            return re.sub(self.pattern, self.replacement, text)
        return text.replace(self.pattern, self.replacement)


def _rule_to_dict(rule: ReplacementRule) -> dict[str, Any]:
    return {
        "pattern": rule.pattern,
        "replacement": rule.replacement,
        "regex": rule.regex,
    }


def _coerce_rule(value: ReplacementRule | dict[str, Any]) -> ReplacementRule:
    if isinstance(value, ReplacementRule):
        return value
    return _parse_rule(value, 1)


def _rule_sort_key(rule: ReplacementRule) -> tuple[int, int]:
    if _is_space_cleanup_rule(rule):
        return (0, 0)
    if rule.regex:
        return (1, -len(rule.pattern))
    return (2, -len(rule.pattern))


def _is_space_cleanup_rule(rule: ReplacementRule) -> bool:
    return (
        rule.regex
        and rule.replacement == ""
        and (
            rule.pattern == SPACE_CLEANUP_PATTERN
            or (
                "[ \\t]+" in rule.pattern
                and "(?<=" in rule.pattern
                and "(?=" in rule.pattern
            )
        )
    )


FORBIDDEN_REGEX_FRAGMENTS = (
    ".*",
    ".+",
    r"\S*",
    r"\w*",
)


def validate_rule_safety(rule: ReplacementRule) -> None:
    if rule.regex:
        try:
            compiled = re.compile(rule.pattern)
        except re.error as exc:
            raise ValueError(f"正则无效: {exc}") from exc
        if any(
            fragment in rule.pattern
            for fragment in FORBIDDEN_REGEX_FRAGMENTS
        ):
            raise ValueError("正则包含被禁止的宽泛通配符。")
        if compiled.search("") is not None:
            raise ValueError("正则不能匹配空字符串。")
        if len(rule.pattern) <= 1:
            raise ValueError("禁止单字全局替换规则。")
    elif len(rule.pattern) <= 1:
        raise ValueError("禁止单字全局替换规则。")


def _validate_rule_safety(rule: ReplacementRule) -> None:
    """Backward-compatible private alias for earlier callers."""
    validate_rule_safety(rule)


def _atomic_write_rules(
    destination: Path,
    rules: Iterable[ReplacementRule],
) -> None:
    payload = {
        "rules": [_rule_to_dict(rule) for rule in rules]
    }
    temporary = destination.with_name(f"{destination.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    try:
        load_postprocess_rules(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def merge_postprocess_rules(
    existing_path: Path | str,
    new_rules: Iterable[ReplacementRule | dict[str, Any]],
) -> dict[str, Any]:
    path = Path(existing_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_file():
        raise ValueError(f"规则路径不是文件: {path}")
    existing = (
        list(load_postprocess_rules(path))
        if path.is_file()
        else []
    )
    candidates = [
        _coerce_rule(value)
        for value in new_rules
    ]
    for rule in candidates:
        validate_rule_safety(rule)

    unique: dict[tuple[str, bool], ReplacementRule] = {
        (rule.pattern, rule.regex): rule
        for rule in existing
    }
    added = 0
    for rule in candidates:
        key = (rule.pattern, rule.regex)
        if key in unique:
            continue
        unique[key] = rule
        added += 1

    merged = sorted(unique.values(), key=_rule_sort_key)
    backup: Path | None = None
    if path.is_file():
        base_time = datetime.now().replace(microsecond=0)
        for offset in range(120):
            timestamp = (
                base_time + timedelta(seconds=offset)
            ).strftime("%Y%m%d_%H%M%S")
            candidate_backup = path.with_name(
                f"{path.name}.bak.{timestamp}"
            )
            if not candidate_backup.exists():
                backup = candidate_backup
                break
        if backup is None:
            raise OSError("无法创建唯一的规则备份文件名。")
        shutil.copy2(path, backup)
    _atomic_write_rules(path, merged)
    return {
        "path": str(path),
        "backup": str(backup) if backup is not None else None,
        "added": added,
        "total": len(merged),
    }


def rollback_last_merge(
    existing_path: Path | str,
) -> dict[str, Any]:
    path = Path(existing_path).expanduser().resolve()
    backups = sorted(
        path.parent.glob(f"{path.name}.bak.*"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not backups:
        raise FileNotFoundError(f"没有可回滚的规则备份: {path}")
    backup = backups[0]
    rules = load_postprocess_rules(backup)
    _atomic_write_rules(path, rules)
    return {
        "path": str(path),
        "restored_from": str(backup),
        "total": len(rules),
    }


def ignored_candidates_path(
    rules_path: Path | str,
) -> Path:
    path = Path(rules_path).expanduser().resolve()
    return path.with_name("ignored_candidates.json")


def load_ignored_candidates(
    rules_path: Path | str | None,
) -> set[tuple[str, str]]:
    if rules_path is None or not str(rules_path).strip():
        return set()
    path = ignored_candidates_path(rules_path)
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    values = data.get("ignored") if isinstance(data, dict) else data
    if not isinstance(values, list):
        raise ValueError("ignored_candidates.json 格式无效。")
    result: set[tuple[str, str]] = set()
    for value in values:
        if not isinstance(value, dict):
            continue
        candidate = value.get("candidate")
        target = (
            value.get("suggested_target")
            or value.get("target")
            or value.get("suggested")
        )
        if isinstance(candidate, str) and isinstance(target, str):
            result.add((candidate, target))
    return result


def add_ignored_candidates(
    rules_path: Path | str | None,
    candidates: Iterable[dict[str, Any] | str],
) -> dict[str, Any]:
    if rules_path is None or not str(rules_path).strip():
        raise ValueError(
            "未配置正式规则文件，忽略名单保持只读。"
        )
    path = ignored_candidates_path(rules_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_ignored_candidates(rules_path)
    added = 0
    for item in candidates:
        if isinstance(item, str):
            pair_value = item
            candidate = ""
            target = ""
            if "->" in pair_value:
                candidate, target = (
                    part.strip() for part in pair_value.split("->", 1)
                )
        else:
            candidate = str(
                item.get("candidate")
                or item.get("wrong")
                or ""
            ).strip()
            target = str(
                item.get("suggested_target")
                or item.get("target")
                or item.get("suggested")
                or ""
            ).strip()
        if not candidate or not target:
            continue
        pair = (candidate, target)
        if pair in existing:
            continue
        existing.add(pair)
        added += 1
    payload = {
        "ignored": [
            {
                "candidate": candidate,
                "suggested_target": target,
            }
            for candidate, target in sorted(existing)
        ]
    }
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return {
        "path": str(path),
        "added": added,
        "total": len(existing),
    }


def _parse_rule(value: Any, index: int) -> ReplacementRule:
    if not isinstance(value, dict):
        raise ValueError(f"后处理规则 #{index} 必须是 JSON 对象。")
    pattern = value.get("pattern")
    replacement = value.get("replacement")
    regex = value.get("regex", False)
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(
            f"后处理规则 #{index} 缺少非空字符串 pattern。"
        )
    if not isinstance(replacement, str):
        raise ValueError(
            f"后处理规则 #{index} 缺少字符串 replacement。"
        )
    if not isinstance(regex, bool):
        raise ValueError(
            f"后处理规则 #{index} 的 regex 必须是布尔值。"
        )
    if regex:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(
                f"后处理规则 #{index} 的正则无效: {exc}"
            ) from exc
    return ReplacementRule(
        pattern=pattern,
        replacement=replacement,
        regex=regex,
    )


def load_postprocess_rules(
    path: Path | str | None,
) -> tuple[ReplacementRule, ...]:
    if path is None or not str(path).strip():
        return ()
    rules_path = Path(path).expanduser().resolve()
    if not rules_path.is_file():
        raise FileNotFoundError(f"后处理规则文件不存在: {rules_path}")
    try:
        data = json.loads(
            rules_path.read_text(encoding="utf-8-sig")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"无法读取后处理规则文件: {rules_path}\n{exc}"
        ) from exc
    rules = data.get("rules") if isinstance(data, dict) else data
    if not isinstance(rules, list):
        raise ValueError(
            "后处理 JSON 顶层必须是规则数组，"
            "或包含 rules 数组的对象。"
        )
    return tuple(
        _parse_rule(value, index)
        for index, value in enumerate(rules, 1)
    )


def apply_postprocess_rules(
    text: str,
    rules: Iterable[ReplacementRule],
) -> str:
    result = text
    for rule in rules:
        result = rule.apply(result)
    return result
