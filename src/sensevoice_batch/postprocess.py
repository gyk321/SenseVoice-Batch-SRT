from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ReplacementRule:
    pattern: str
    replacement: str
    regex: bool = False

    def apply(self, text: str) -> str:
        if self.regex:
            return re.sub(self.pattern, self.replacement, text)
        return text.replace(self.pattern, self.replacement)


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
