from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sensevoice_batch.srt_output import META_TAG_PATTERN, is_valid_srt


TIMELINE = re.compile(
    r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> "
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})$"
)


def timestamp_seconds(parts: tuple[str, ...]) -> float:
    return (
        int(parts[0]) * 3600
        + int(parts[1]) * 60
        + int(parts[2])
        + int(parts[3]) / 1000
    )


def validate(path: Path) -> dict:
    if not is_valid_srt(path):
        raise ValueError(f"不是有效 SRT: {path}")
    text = path.read_text(encoding="utf-8-sig")
    if META_TAG_PATTERN.search(text) or "/sil" in text.lower():
        raise ValueError(f"存在未清理标签: {path}")

    previous_end = -1.0
    cue_count = 0
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        lines = block.splitlines()
        expected_index = cue_count + 1
        if int(lines[0].strip()) != expected_index:
            raise ValueError(f"序号不连续: {path} -> {lines[0]}")
        match = TIMELINE.fullmatch(lines[1].strip())
        if match is None:
            raise ValueError(f"时间轴不合法: {path}")
        parts = match.groups()
        start = timestamp_seconds(parts[:4])
        end = timestamp_seconds(parts[4:])
        if start < previous_end - 0.002 or end < start:
            raise ValueError(f"时间轴倒退: {path} -> {lines[1]}")
        if not "".join(lines[2:]).strip():
            raise ValueError(f"空字幕块: {path} -> {expected_index}")
        previous_end = end
        cue_count += 1
    return {
        "path": str(path),
        "cue_count": cue_count,
        "last_end": previous_end,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    results = [validate(path.resolve()) for path in args.files]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
