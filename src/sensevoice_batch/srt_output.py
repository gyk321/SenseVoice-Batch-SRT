from __future__ import annotations

import os
import re
from pathlib import Path


META_TAG_PATTERN = re.compile(r"<\|[^|<>]+\|>")
TIMELINE_PATTERN = re.compile(
    r"^\d{2,}:\d{2}:\d{2},\d{3} --> "
    r"\d{2,}:\d{2}:\d{2},\d{3}$"
)


def clean_caption_text(text: str) -> str:
    text = META_TAG_PATTERN.sub("", text)
    text = re.sub(r"\s*/sil\s*", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def has_visible_text(text: str) -> bool:
    return any(character.isalnum() for character in text)


def format_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return (
        f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},"
        f"{milliseconds:03d}"
    )


def srt_paths(source: Path) -> tuple[Path, Path]:
    final_path = source.with_suffix(".srt")
    return final_path, Path(f"{final_path}.tmp")


def remove_stale_temporary(source: Path) -> None:
    _final_path, temporary = srt_paths(source)
    temporary.unlink(missing_ok=True)


def is_valid_srt(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        text = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        return False
    if not text:
        return False

    found_cue = False
    for block in re.split(r"\r?\n\s*\r?\n", text):
        lines = [line.strip() for line in block.splitlines()]
        if len(lines) < 3 or not lines[0].isdigit():
            return False
        if not TIMELINE_PATTERN.fullmatch(lines[1]):
            return False
        if not any(lines[2:]):
            return False
        found_cue = True
    return found_cue


class AtomicSrtWriter:
    def __init__(self, source: Path) -> None:
        self.final_path, self.temporary_path = srt_paths(source)
        self._file = None
        self._index = 0
        self._committed = False

    def __enter__(self) -> "AtomicSrtWriter":
        self.temporary_path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary_path.unlink(missing_ok=True)
        self._file = self.temporary_path.open(
            "w",
            encoding="utf-8",
            newline="\n",
        )
        return self

    def add_cue(self, start: float, end: float, text: str) -> bool:
        if self._file is None:
            raise RuntimeError("SRT writer 尚未打开。")
        content = clean_caption_text(text)
        if not content or not has_visible_text(content):
            return False
        if end <= start:
            end = start + 0.2
        self._index += 1
        self._file.write(f"{self._index}\n")
        self._file.write(
            f"{format_timestamp(start)} --> {format_timestamp(end)}\n"
        )
        self._file.write(content)
        self._file.write("\n\n")
        return True

    def commit(self) -> Path:
        if self._file is None:
            raise RuntimeError("SRT writer 尚未打开。")
        if self._index == 0:
            if self._file is not None:
                self._file.close()
                self._file = None
            self.temporary_path.unlink(missing_ok=True)
            raise RuntimeError("识别完成后没有有效字幕。")

        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        self._file = None
        os.replace(self.temporary_path, self.final_path)
        self._committed = True
        return self.final_path

    def abort(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        self.temporary_path.unlink(missing_ok=True)

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is not None:
            self.abort()
        elif not self._committed:
            self.abort()
        return False
