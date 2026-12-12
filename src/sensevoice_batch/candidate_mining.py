from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

from pypinyin import Style, lazy_pinyin
from pypinyin.phrases_dict import phrases_dict

from .postprocess import (
    SPACE_CLEANUP_PATTERN,
    apply_postprocess_rules,
    ignored_candidates_path,
    load_ignored_candidates,
    load_postprocess_rules,
)

SPACE_RULE_PATTERN = SPACE_CLEANUP_PATTERN


TIMELINE_PATTERN = re.compile(
    r"^\d{2,}:\d{2}:\d{2},\d{3} --> "
    r"\d{2,}:\d{2}:\d{2},\d{3}$"
)
HAN_RUN_PATTERN = re.compile(r"[\u3400-\u9fff]{2,}")
HAN_SPACE_PATTERN = re.compile(
    r"(?<=[\u3400-\u9fff])[ \t]+(?=[\u3400-\u9fff])"
)
FOREIGN_SCRIPT_PATTERN = re.compile(
    r"[\u3040-\u30ff]+|[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]+"
)
ENGLISH_TOKEN_PATTERN = re.compile(
    r"[A-Za-z]+(?:['-][A-Za-z]+)*"
)
MIXED_CJK_LATIN_PATTERN = re.compile(
    r"[\u3400-\u9fff][A-Za-z]{1,2}[\u3400-\u9fff]"
)
# `phrases_dict` is supplemented only for a few common subtitle words that
# are absent from its phrase table. Keep this list small: a generated string
# should not become "legitimate" merely because it occurs in the corpus.
SUPPLEMENTAL_COMMON_WORDS = {
    "皇叔",
    "美眉",
    "直播间",
    "弹幕",
    "房管",
    "道歉",
    "切片",
    "锅盖",
    "小妍",
    "冷水鱼",
}


@dataclass(frozen=True)
class Cue:
    file: str
    index: int
    time: str
    text: str
    source_text: str | None = None


def parse_srt(path: Path, root: Path) -> list[Cue]:
    text = path.read_text(encoding="utf-8-sig").strip()
    try:
        relative = str(path.relative_to(root))
    except ValueError:
        relative = str(path)
    result: list[Cue] = []
    for block in re.split(r"\r?\n\s*\r?\n", text):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            continue
        timeline = lines[1].strip()
        if not TIMELINE_PATTERN.fullmatch(timeline):
            continue
        content = " ".join(line.strip() for line in lines[2:] if line.strip())
        if content:
            result.append(
                Cue(
                    file=relative,
                    index=int(lines[0].strip()),
                    time=timeline.split(" --> ", 1)[0],
                    text=content,
                )
            )
    return result


@lru_cache(maxsize=200_000)
def _syllable(character: str) -> str:
    values = lazy_pinyin(character, style=Style.NORMAL, errors="ignore")
    return values[0].lower() if values else character


def _syllables(text: str) -> tuple[str, ...]:
    return tuple(_syllable(character) for character in text)


def _fuzzy_syllable(value: str) -> str:
    if value.startswith(("zh", "ch", "sh")):
        value = {"zh": "z", "ch": "c", "sh": "s"}[value[:2]] + value[2:]
    if value.startswith("n"):
        value = "l" + value[1:]
    for source, target in (
        ("ang", "an"),
        ("eng", "en"),
        ("ing", "in"),
    ):
        if value.endswith(source):
            value = value[: -len(source)] + target
            break
    return value


@lru_cache(maxsize=200_000)
def phonetic_key(text: str, fuzzy: bool = False) -> str:
    syllables = _syllables(text)
    if fuzzy:
        syllables = tuple(_fuzzy_syllable(value) for value in syllables)
    return "|".join(syllables)


def _one_character_difference(left: str, right: str) -> bool:
    return (
        len(left) == len(right)
        and left != right
        and sum(a != b for a, b in zip(left, right)) == 1
    )


def _is_common_chinese_word(
    value: str,
) -> bool:
    return (
        value in SUPPLEMENTAL_COMMON_WORDS
        or value in phrases_dict
    )


def _context_rule(item: dict) -> dict | None:
    for context in item.get("contexts", []):
        text = context["text"]
        wrong = item["wrong"]
        found = text.find(wrong)
        if found < 0:
            continue
        prefix = ""
        suffix = ""
        if found > 0 and "\u3400" <= text[found - 1] <= "\u9fff":
            prefix = re.escape(text[found - 1])
        after = found + len(wrong)
        if after < len(text) and "\u3400" <= text[after] <= "\u9fff":
            suffix = re.escape(text[after])
        if prefix or suffix:
            return {
                "pattern": (
                    f"(?<={prefix}){re.escape(wrong)}(?={suffix})"
                ),
                "replacement": item["suggested"],
                "regex": True,
            }
    return None


def _rule_match_count(rule: dict, cues: list[Cue]) -> int:
    if rule["regex"]:
        pattern = re.compile(rule["pattern"])
        return sum(len(pattern.findall(cue.text)) for cue in cues)
    return sum(cue.text.count(rule["pattern"]) for cue in cues)


def _rule_example(rule: dict, item: dict) -> tuple[str, str]:
    before = item["contexts"][0]["text"] if item["contexts"] else ""
    if not before:
        return "", ""
    if rule["regex"]:
        after = re.sub(
            rule["pattern"],
            rule["replacement"],
            before,
        )
    else:
        after = before.replace(rule["pattern"], rule["replacement"])
    return before, after


def _append_context(
    mapping: dict[str, list[dict[str, str]]],
    key: str,
    cue: Cue,
) -> None:
    values = mapping[key]
    if any(
        value["file"] == cue.file and value["time"] == cue.time
        for value in values
    ):
        return
    if len(values) < 3:
        values.append(
            {
                "file": cue.file,
                "time": cue.time,
                "text": cue.source_text or cue.text,
            }
        )


def _target_candidates(
    cues: list[Cue],
    targets: list[str],
) -> list[dict]:
    candidates: dict[tuple[str, str], dict] = {}
    for target in targets:
        if (
            len(target) < 2
            or not all("\u3400" <= char <= "\u9fff" for char in target)
        ):
            continue
        size = len(target)
        for cue in cues:
            for run in HAN_RUN_PATTERN.findall(cue.text):
                for start in range(0, len(run) - size + 1):
                    candidate = run[start : start + size]
                    if candidate == target:
                        continue
                    exact = phonetic_key(candidate) == phonetic_key(target)
                    fuzzy = not exact and (
                        phonetic_key(candidate, True)
                        == phonetic_key(target, True)
                    )
                    if not exact and not fuzzy:
                        continue
                    key = (target, candidate)
                    record = candidates.setdefault(
                        key,
                        {
                            "category": "target_homophone",
                            "wrong": candidate,
                            "suggested": target,
                            "count": 0,
                            "phonetic": "exact" if exact else "fuzzy",
                            "contexts": [],
                            "note": "",
                        },
                    )
                    record["count"] += 1
                    _append_context(
                        {
                            candidate: record["contexts"]
                        },
                        candidate,
                        cue,
                    )
    result = list(candidates.values())
    for item in result:
        item["priority"] = item["count"] * (
            3 if item["phonetic"] == "exact" else 2
        )
        if len(item["wrong"]) == 2:
            prefix = ""
            suffix = ""
            context = item["contexts"][0]["text"] if item["contexts"] else ""
            found = context.find(item["wrong"])
            if found > 0 and "\u3400" <= context[found - 1] <= "\u9fff":
                prefix = context[found - 1]
            after = found + len(item["wrong"]) if found >= 0 else -1
            if after >= 0 and after < len(context):
                if "\u3400" <= context[after] <= "\u9fff":
                    suffix = context[after]
            if prefix or suffix:
                item["note"] = (
                    "2 字词有歧义，建议使用上下文正则："
                    f"(?<={prefix or ''}){re.escape(item['wrong'])}"
                    f"(?={suffix or ''})"
                )
            else:
                item["note"] = "2 字词有歧义，建议增加上下文后再做正则替换。"
    return sorted(
        result,
        key=lambda value: (value["priority"], value["count"]),
        reverse=True,
    )[:40]


def _unsupervised_candidates(
    cues: list[Cue],
) -> list[dict]:
    counts: Counter[str] = Counter()
    contexts: dict[str, list[dict[str, str]]] = defaultdict(list)
    for cue in cues:
        for run in HAN_RUN_PATTERN.findall(cue.text):
            for size in (3, 4):
                for start in range(0, len(run) - size + 1):
                    word = run[start : start + size]
                    counts[word] += 1
                    _append_context(contexts, word, cue)

    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for word, count in counts.items():
        if count >= 2:
            groups[phonetic_key(word, True)].append((word, count))

    found: dict[str, dict] = {}
    for values in groups.values():
        high = [(word, count) for word, count in values if count >= 5]
        low = [(word, count) for word, count in values if count >= 2]
        for anchor, anchor_count in high:
            for variant, variant_count in low:
                if (
                    anchor == variant
                    or variant_count >= anchor_count
                    or anchor_count < variant_count * 3
                    or not _one_character_difference(anchor, variant)
                ):
                    continue
                current = found.get(variant)
                if current is None or anchor_count > current["anchor_count"]:
                    found[variant] = {
                        "category": "unsupervised_homophone",
                        "wrong": variant,
                        "suggested": anchor,
                        "count": variant_count,
                        "anchor_count": anchor_count,
                        "phonetic": (
                            "exact"
                            if phonetic_key(anchor) == phonetic_key(variant)
                            else "fuzzy"
                        ),
                        "contexts": contexts[variant],
                        "note": (
                            "低频形式自动归一到高频锚点，"
                            "仍需人工确认语义。"
                        ),
                        "priority": anchor_count - variant_count,
                    }
    return sorted(
        found.values(),
        key=lambda value: (value["priority"], value["count"]),
        reverse=True,
    )[:40]


def _english_candidates(cues: list[Cue]) -> list[dict]:
    forms: dict[str, Counter[str]] = defaultdict(Counter)
    contexts: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for cue in cues:
        for token in ENGLISH_TOKEN_PATTERN.findall(cue.text):
            form = token.casefold()
            forms[form][token] += 1
            values = contexts[(form, token)]
            if not any(
                item["file"] == cue.file and item["time"] == cue.time
                for item in values
            ) and len(values) < 3:
                values.append(
                    {
                        "file": cue.file,
                        "time": cue.time,
                        "text": cue.source_text or cue.text,
                    }
                )

    result: list[dict] = []
    for form, variants in forms.items():
        total = sum(variants.values())
        canonical, canonical_count = variants.most_common(1)[0]
        if len(variants) > 1 and total >= 3:
            for variant, count in variants.most_common()[1:]:
                result.append(
                    {
                        "category": "english_case",
                        "wrong": variant,
                        "suggested": canonical,
                        "count": count,
                        "canonical_count": canonical_count,
                        "contexts": contexts[(form, variant)],
                        "note": f"同一英文词共出现 {total} 次，大小写不一致。",
                        "priority": count,
                    }
                )
        if 2 <= len(canonical) <= 4 and total >= 5:
            result.append(
                {
                    "category": "english_abbreviation",
                    "wrong": form,
                    "suggested": canonical,
                    "count": total,
                    "contexts": contexts[(form, canonical)],
                    "note": "高频英文短缩写，需确认固定大小写。",
                    "priority": total,
                }
            )
    for cue in cues:
        for match in MIXED_CJK_LATIN_PATTERN.finditer(cue.text):
            value = match.group(0)
            result.append(
                {
                    "category": "cjk_latin_mix",
                    "wrong": value,
                    "suggested": "人工确认",
                    "count": 1,
                    "contexts": [
                        {
                            "file": cue.file,
                            "time": cue.time,
                            "text": cue.source_text or cue.text,
                        }
                    ],
                    "note": "汉字之间夹杂 1–2 个字母，可能是英文品牌或误识。",
                    "priority": 1,
                }
            )
    return sorted(
        result,
        key=lambda value: (value["priority"], value["count"]),
        reverse=True,
    )[:40]


def _format_candidates(cues: list[Cue]) -> tuple[list[dict], list[dict]]:
    spaces: dict[str, dict] = {}
    foreign: dict[str, dict] = {}
    for cue in cues:
        for match in HAN_SPACE_PATTERN.finditer(cue.text):
            key = f"汉字间空格 x{len(match.group(0))}"
            item = spaces.setdefault(
                key,
                {
                    "category": "han_space",
                    "wrong": "汉字间空格",
                    "suggested": "删除空格",
                    "count": 0,
                    "contexts": [],
                    "note": "",
                    "priority": 0,
                },
            )
            item["count"] += 1
            if len(item["contexts"]) < 3:
                item["contexts"].append(
                    {
                        "file": cue.file,
                        "time": cue.time,
                        "text": cue.source_text or cue.text,
                    }
                )
        for match in FOREIGN_SCRIPT_PATTERN.finditer(cue.text):
            value = match.group(0)
            item = foreign.setdefault(
                value,
                {
                    "category": "foreign_script",
                    "wrong": value,
                    "suggested": "人工确认/删除",
                    "count": 0,
                    "contexts": [],
                    "note": "检测到日文假名或韩文残留。",
                    "priority": 0,
                },
            )
            item["count"] += 1
            if len(item["contexts"]) < 3:
                item["contexts"].append(
                    {
                        "file": cue.file,
                        "time": cue.time,
                        "text": cue.source_text or cue.text,
                    }
                )
    space_rows = sorted(
        spaces.values(),
        key=lambda value: value["count"],
        reverse=True,
    )
    foreign_rows = sorted(
        foreign.values(),
        key=lambda value: value["count"],
        reverse=True,
    )
    return space_rows, foreign_rows


def _classify_candidates(
    target_candidates: list[dict],
    unsupervised: list[dict],
    english: list[dict],
    space_rows: list[dict],
    foreign_rows: list[dict],
    _targets: list[str],
    cues: list[Cue],
) -> tuple[list[dict], list[dict]]:
    candidates: list[dict] = []
    for item in space_rows:
        candidates.append(
            {
                **item,
                "tier": "A",
                "tier_reason": "汉字间空格清理",
                "in_dictionary": False,
                "rule": {
                    "pattern": SPACE_CLEANUP_PATTERN,
                    "replacement": "",
                    "regex": True,
                },
            }
        )
    for item in target_candidates:
        in_dictionary = _is_common_chinese_word(item["wrong"])
        common = (
            len(item["wrong"]) == 2
            or in_dictionary
        )
        exact_long = (
            len(item["wrong"]) >= 3
            and not common
            and item["phonetic"] == "exact"
        )
        rule = (
            {
                "pattern": item["wrong"],
                "replacement": item["suggested"],
                "regex": False,
            }
            if exact_long
            else _context_rule(item)
        )
        candidates.append(
            {
                **item,
                "tier": "B" if common or not exact_long else "A",
                "in_dictionary": in_dictionary,
                "tier_reason": (
                    "2 字词或标准词典合法词"
                    if common
                    else (
                        "3 字以上精确同音且不在标准词典"
                        if exact_long
                        else "模糊音候选"
                    )
                ),
                "rule": rule,
            }
        )
    for item in unsupervised:
        in_dictionary = _is_common_chinese_word(item["wrong"])
        common = in_dictionary
        strong_exact = (
            len(item["wrong"]) >= 3
            and not common
            and item["phonetic"] == "exact"
            and item["count"] >= 2
            and item["anchor_count"] >= item["count"] * 4
        )
        rule = None
        if strong_exact:
            rule = {
                "pattern": item["wrong"],
                "replacement": item["suggested"],
                "regex": False,
            }
        candidates.append(
            {
                **item,
                "tier": "A" if strong_exact else "B",
                "in_dictionary": in_dictionary,
                "tier_reason": (
                    "无监督高置信 3 字以上精确同音变体"
                    if strong_exact
                    else "无监督低频同音变体"
                ),
                "rule": rule,
            }
        )
    for item in english:
        rule = None
        tier = "B"
        reason = "英文或中英混排需复核"
        if item["category"] == "english_case":
            rule = {
                "pattern": (
                    rf"(?<![A-Za-z]){re.escape(item['wrong'])}"
                    r"(?![A-Za-z])"
                ),
                "replacement": item["suggested"],
                "regex": True,
            }
            if (
                item.get("canonical_count", 0) >= 5
                and item["count"] >= 2
                and any(
                    character.isupper()
                    for character in item["suggested"]
                )
                and item.get("canonical_count", 0)
                >= item["count"] * 2
            ):
                tier = "A"
                reason = "高置信英文大小写统一"
        elif item["category"] == "english_abbreviation":
            rule = {
                "pattern": (
                    rf"(?<![A-Za-z]){re.escape(item['wrong'])}"
                    r"(?![A-Za-z])"
                ),
                "replacement": item["suggested"],
                "regex": True,
            }
        candidates.append(
            {
                **item,
                "tier": tier,
                "in_dictionary": False,
                "tier_reason": reason,
                "rule": rule,
            }
        )
    for item in foreign_rows:
        candidates.append(
            {
                **item,
                "tier": "B",
                "in_dictionary": False,
                "tier_reason": "外语残留需人工判断",
                "rule": None,
            }
        )

    result: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for index, item in enumerate(candidates, 1):
        key = (
            item.get("category", ""),
            item["wrong"],
            item["suggested"],
        )
        if key in seen:
            continue
        seen.add(key)
        rule = item.get("rule")
        if rule is not None:
            try:
                if rule["regex"]:
                    re.compile(rule["pattern"])
                if not rule["regex"] and len(rule["pattern"]) <= 1:
                    rule = None
            except re.error:
                rule = None
        matches = _rule_match_count(rule, cues) if rule else 0
        before, after = _rule_example(rule, item) if rule else ("", "")
        contexts = list(item.get("contexts") or [])
        result.append(
            {
                **item,
                "id": f"cand_{index:03d}",
                "candidate": item["wrong"],
                "suggested_target": item["suggested"],
                "match_type": (
                    item.get("phonetic")
                    or item.get("category", "")
                ),
                "in_dictionary": bool(
                    item.get("in_dictionary", False)
                ),
                "samples": contexts,
                "contexts": contexts,
                "rule": rule,
                "matches": matches,
                "before": before,
                "after": after,
                "approved": item["tier"] == "A" and rule is not None,
            }
        )

    rules: list[tuple[int, int, dict]] = []
    for item in result:
        rule = item.get("rule")
        if item["tier"] != "A" or rule is None:
            continue
        group = 0 if (
            rule["regex"]
            and rule["pattern"] == SPACE_CLEANUP_PATTERN
        ) else (
            1 if rule["regex"] else 2
        )
        rules.append((group, -len(rule["pattern"]), rule))

    draft: list[dict] = []
    seen_rules: set[tuple[str, str, bool]] = set()
    for _group, _length, rule in sorted(rules, key=lambda value: value[:2]):
        key = (
            rule["pattern"],
            rule["replacement"],
            rule["regex"],
        )
        if key in seen_rules or len(rule["pattern"]) <= 1:
            continue
        seen_rules.add(key)
        draft.append(rule)
    return result, draft


def _count_rule_matches(text: str, rule: dict) -> int:
    if rule["regex"]:
        return len(re.findall(rule["pattern"], text))
    return text.count(rule["pattern"])


def _context_markdown(contexts: Iterable[dict[str, str]]) -> list[str]:
    return [
        (
            f"  - `{context['file']}` @ `{context['time']}`："
            f"{context['text']}"
        )
        for context in contexts
    ]


def _candidate_section(
    title: str,
    rows: list[dict],
    intro: str,
) -> list[str]:
    lines = [f"## {title}", "", intro, ""]
    if not rows:
        lines.extend(["_未发现候选。_", ""])
        return lines
    lines.extend(
        [
            "| 分级 | 词典 | 次数 | 疑似错词 | 建议目标词 | 命中 | 说明 |",
            "|---:|:---:|---:|---|---|---:|---|",
        ]
    )
    for row in rows:
        note = row.get("note") or row.get("phonetic", "")
        lines.append(
            f"| {row.get('tier', '')} | "
            f"{'是' if row.get('in_dictionary') else '否'} | "
            f"{row['count']} | "
            f"`{row['wrong']}` | `{row['suggested']}` | "
            f"{row.get('matches', 0)} | "
            f"{row.get('tier_reason', '')} {note} |"
        )
        lines.extend(_context_markdown(row["contexts"]))
        lines.append("")
    return lines


def mine_srt_files(
    srt_files: Iterable[Path],
    rules_path: Path | None,
    target_words: list[str],
    output_dir: Path,
    source_label: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    output_dir = output_dir.expanduser().resolve()
    files = sorted(
        {
            path.expanduser().resolve()
            for path in srt_files
            if path.is_file() and path.suffix.lower() == ".srt"
        }
    )
    if not files:
        raise FileNotFoundError("没有找到可扫描的 SRT 文件。")
    try:
        common_root = Path(
            os.path.commonpath([str(path.parent) for path in files])
        )
    except ValueError:
        common_root = files[0].parent

    rules_file = (
        Path(rules_path).expanduser().resolve()
        if rules_path is not None and str(rules_path).strip()
        else None
    )
    existing_rules = load_postprocess_rules(
        rules_file
        if rules_file is not None and rules_file.is_file()
        else None
    )
    cues: list[Cue] = []
    for path in files:
        for cue in parse_srt(path, common_root):
            cues.append(
                Cue(
                    file=cue.file,
                    index=cue.index,
                    time=cue.time,
                    text=apply_postprocess_rules(
                        cue.text,
                        existing_rules,
                    ),
                    source_text=cue.text,
                )
            )
    if progress:
        progress(f"已解析 {len(files)} 个 SRT、{len(cues)} 条字幕。")

    targets = [
        word.strip()
        for word in target_words
        if word.strip()
    ]
    target_candidates = _target_candidates(cues, targets)
    unsupervised = _unsupervised_candidates(cues)
    english = _english_candidates(cues)
    spaces, foreign = _format_candidates(cues)
    review_candidates, draft_rules = _classify_candidates(
        target_candidates,
        unsupervised,
        english,
        spaces,
        foreign,
        targets,
        cues,
    )
    ignored = load_ignored_candidates(rules_file)
    ignored_filtered = [
        item
        for item in review_candidates
        if (item["wrong"], item["suggested"]) in ignored
    ]
    review_candidates = [
        item
        for item in review_candidates
        if (item["wrong"], item["suggested"]) not in ignored
    ]
    visible_rule_keys = {
        (item["rule"]["pattern"], item["rule"]["replacement"])
        for item in review_candidates
        if item.get("rule") is not None
    }
    draft_rules = [
        rule
        for rule in draft_rules
        if (rule["pattern"], rule["replacement"]) in visible_rule_keys
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    draft_path = output_dir / "draft_rules.json"
    review_path = output_dir / "review_candidates.json"
    draft_path.write_text(
        json.dumps(
            {"rules": draft_rules},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    load_postprocess_rules(draft_path)
    review_path.write_text(
        json.dumps(
            {
                "rules_file": str(rules_file) if rules_file else None,
                "safe_write_enabled": bool(rules_file),
                "ignored_path": (
                    str(ignored_candidates_path(rules_file))
                    if rules_file
                    else None
                ),
                "ignored_filtered_count": len(ignored_filtered),
                "candidates": review_candidates,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# SRT 错词候选报告",
        "",
        f"- 扫描来源：{source_label or common_root}",
        f"- 文件数：{len(files)}",
        f"- 字幕条数：{len(cues)}",
        f"- 已有规则：`{rules_file or '无'}`",
        (
            "- 忽略名单："
            f"`{ignored_candidates_path(rules_file)}`"
            if rules_file
            else "- 忽略名单：未配置"
        ),
        f"- 已过滤忽略候选：{len(ignored_filtered)}",
        f"- 目标词：{', '.join(targets) or '未指定'}",
        "",
    ]
    lines += _candidate_section(
        "1. 目标词同音/近音候选",
        [
            item
            for item in review_candidates
            if item["category"] == "target_homophone"
        ],
        "基于精确拼音和项目指定的模糊音规则。",
    )
    lines += _candidate_section(
        "2. 无监督 3–4 字同音变体",
        [
            item
            for item in review_candidates
            if item["category"] == "unsupervised_homophone"
        ],
        "以高频形式作为锚点，低频形式仍需人工确认。",
    )
    lines += _candidate_section(
        "3. 英文大小写与中英混排",
        [
            item
            for item in review_candidates
            if item["category"]
            in {
                "english_case",
                "english_abbreviation",
                "cjk_latin_mix",
            }
        ],
        "大小写替换只在报告中自动建议，草稿仅收录高置信项。",
    )
    lines += _candidate_section(
        "4. 格式与外语残留",
        [
            item
            for item in review_candidates
            if item["category"] in {"han_space", "foreign_script"}
        ],
        "外语残留不会自动进入草稿；汉字间空格会优先进入格式化规则。",
    )
    (output_dir / "candidates_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    diffs: list[dict] = []
    current_texts = [cue.text for cue in cues]
    for rule_index, rule in enumerate(draft_rules, 1):
        matches = sum(
            _count_rule_matches(text, rule)
            for text in current_texts
        )
        samples: list[dict[str, str]] = []
        next_texts: list[str] = []
        for cue, text in zip(cues, current_texts):
            after = (
                re.sub(rule["pattern"], rule["replacement"], text)
                if rule["regex"]
                else text.replace(
                    rule["pattern"],
                    rule["replacement"],
                )
            )
            next_texts.append(after)
            if text != after and len(samples) < 3:
                samples.append(
                    {
                        "file": cue.file,
                        "time": cue.time,
                        "before": text,
                        "after": after,
                    }
                )
        diffs.append(
            {
                "index": rule_index,
                "rule": rule,
                "matches": matches,
                "samples": samples,
            }
        )
        current_texts = next_texts

    diff_lines = [
        "# Draft rules dry-run",
        "",
        f"- SRT 文件：{len(files)}",
        f"- 字幕条数：{len(cues)}",
        f"- 草稿规则：{len(draft_rules)}",
        "",
    ]
    for item in diffs:
        rule = item["rule"]
        diff_lines.extend(
            [
                f"## Rule {item['index']}",
                "",
                f"- pattern: `{rule['pattern']}`",
                f"- replacement: `{rule['replacement']}`",
                f"- regex: `{rule['regex']}`",
                f"- total matches: **{item['matches']}**",
                "",
            ]
        )
        for sample in item["samples"]:
            diff_lines.extend(
                [
                    f"- `{sample['file']}` @ `{sample['time']}`",
                    f"  - 原句：{sample['before']}",
                    f"  - 替换后：{sample['after']}",
                ]
            )
        diff_lines.append("")

    risky = [
        item
        for item in diffs
        if (
            not item["rule"]["regex"]
            and len(item["rule"]["pattern"]) <= 2
        )
    ]
    diff_lines.extend(["## 高风险提醒", ""])
    if risky:
        for item in risky:
            diff_lines.append(
                f"- Rule {item['index']} 为短词全局替换，请人工确认。"
            )
    else:
        diff_lines.append(
            "- 草稿未包含单字或 2 字以下全局精确替换。"
        )
    (output_dir / "dry_run_diff.md").write_text(
        "\n".join(diff_lines),
        encoding="utf-8",
    )

    top = sorted(
        review_candidates,
        key=lambda value: (value["priority"], value["count"]),
        reverse=True,
    )[:15]
    return {
        "source_label": source_label or str(common_root),
        "output_dir": str(output_dir),
        "srt_files": len(files),
        "cue_count": len(cues),
        "draft_rule_count": len(draft_rules),
        "review_candidates": review_candidates,
        "review_candidates_path": str(review_path),
        "tier_a_count": sum(
            item["tier"] == "A" for item in review_candidates
        ),
        "tier_b_count": sum(
            item["tier"] == "B" for item in review_candidates
        ),
        "ignored_candidates_path": (
            str(ignored_candidates_path(rules_file))
            if rules_file
            else None
        ),
        "ignored_filtered_count": len(ignored_filtered),
        "rules_path": str(rules_file) if rules_file else None,
        "target_words": targets,
        "corpus_texts": [cue.text for cue in cues],
        "top_candidates": top,
        "draft_rules_path": str(draft_path),
        "candidates_report_path": str(
            output_dir / "candidates_report.md"
        ),
        "dry_run_diff_path": str(output_dir / "dry_run_diff.md"),
    }


def mine_srt_history(
    srt_dir: Path,
    rules_path: Path | None,
    target_words: list[str],
    output_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> dict:
    srt_dir = srt_dir.expanduser().resolve()
    if not srt_dir.is_dir():
        raise FileNotFoundError(f"SRT 目录不存在: {srt_dir}")
    return mine_srt_files(
        srt_files=srt_dir.rglob("*.srt"),
        rules_path=rules_path,
        target_words=target_words,
        output_dir=output_dir,
        source_label=str(srt_dir),
        progress=progress,
    )
