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

from .postprocess import (
    apply_postprocess_rules,
    load_postprocess_rules,
)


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


@dataclass(frozen=True)
class Cue:
    file: str
    index: int
    time: str
    text: str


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
                "text": cue.text,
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
                        "text": cue.text,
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
                            "text": cue.text,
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
                        "text": cue.text,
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
                        "text": cue.text,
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


def _build_draft_rules(
    target_candidates: list[dict],
    unsupervised: list[dict],
    english: list[dict],
    space_rows: list[dict],
) -> list[dict]:
    rules: list[tuple[int, int, dict]] = []
    if space_rows:
        rules.append(
            (
                0,
                0,
                {
                    "pattern": (
                        r"(?<=[\u3400-\u9fff])[ \t]+"
                        r"(?=[\u3400-\u9fff])"
                    ),
                    "replacement": "",
                    "regex": True,
                },
            )
        )

    for item in english:
        if (
            item["category"] == "english_case"
            and item.get("canonical_count", 0) >= 5
            and item["count"] >= 2
            and any(character.isupper() for character in item["suggested"])
            and item.get("canonical_count", 0) >= item["count"] * 2
        ):
            rules.append(
                (
                    1,
                    -len(item["wrong"]),
                    {
                        "pattern": (
                            rf"(?<![A-Za-z]){re.escape(item['wrong'])}"
                            r"(?![A-Za-z])"
                        ),
                        "replacement": item["suggested"],
                        "regex": True,
                    },
                )
            )

    for item in target_candidates:
        if (
            len(item["wrong"]) >= 3
            and item["count"] >= 2
            and item["phonetic"] == "exact"
        ):
            rules.append(
                (
                    2,
                    -len(item["wrong"]),
                    {
                        "pattern": item["wrong"],
                        "replacement": item["suggested"],
                        "regex": False,
                    },
                )
            )

    for item in unsupervised:
        if (
            len(item["wrong"]) == 4
            and item["count"] >= 2
            and item["anchor_count"] >= item["count"] * 4
            and item["phonetic"] == "exact"
        ):
            rules.append(
                (
                    2,
                    -len(item["wrong"]),
                    {
                        "pattern": item["wrong"],
                        "replacement": item["suggested"],
                        "regex": False,
                    },
                )
            )

    result: list[dict] = []
    seen: set[tuple[str, str, bool]] = set()
    for _group, _length, rule in sorted(rules, key=lambda value: value[:2]):
        key = (rule["pattern"], rule["replacement"], rule["regex"])
        if key in seen or len(rule["pattern"]) <= 1:
            continue
        seen.add(key)
        result.append(rule)
    return result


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
            "| 次数 | 疑似错词 | 建议目标词 | 置信/说明 |",
            "|---:|---|---|---|",
        ]
    )
    for row in rows:
        note = row.get("note") or row.get("phonetic", "")
        lines.append(
            f"| {row['count']} | `{row['wrong']}` | "
            f"`{row['suggested']}` | {note} |"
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

    existing_rules = load_postprocess_rules(rules_path)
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
    draft_rules = _build_draft_rules(
        target_candidates,
        unsupervised,
        english,
        spaces,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    draft_path = output_dir / "draft_rules.json"
    draft_path.write_text(
        json.dumps(
            {"rules": draft_rules},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    load_postprocess_rules(draft_path)

    lines = [
        "# SRT 错词候选报告",
        "",
        f"- 扫描来源：{source_label or common_root}",
        f"- 文件数：{len(files)}",
        f"- 字幕条数：{len(cues)}",
        f"- 已有规则：`{rules_path or '无'}`",
        f"- 目标词：{', '.join(targets) or '未指定'}",
        "",
    ]
    lines += _candidate_section(
        "1. 目标词同音/近音候选",
        target_candidates,
        "基于精确拼音和项目指定的模糊音规则。",
    )
    lines += _candidate_section(
        "2. 无监督 3–4 字同音变体",
        unsupervised,
        "以高频形式作为锚点，低频形式仍需人工确认。",
    )
    lines += _candidate_section(
        "3. 英文大小写与中英混排",
        english,
        "大小写替换只在报告中自动建议，草稿仅收录高置信项。",
    )
    lines += _candidate_section(
        "4. 格式与外语残留",
        spaces + foreign,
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

    all_candidates = (
        target_candidates + unsupervised + english + spaces + foreign
    )
    top = sorted(
        all_candidates,
        key=lambda value: (value["priority"], value["count"]),
        reverse=True,
    )[:15]
    return {
        "source_label": source_label or str(common_root),
        "output_dir": str(output_dir),
        "srt_files": len(files),
        "cue_count": len(cues),
        "draft_rule_count": len(draft_rules),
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
