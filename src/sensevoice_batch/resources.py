from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path


MEDIA_DURATION_PATTERN = re.compile(
    r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)"
)


def resource_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2]


def find_ffmpeg(root: Path) -> Path:
    bundled = root / "assets" / "ffmpeg.exe"
    if bundled.is_file():
        return bundled
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return Path(system_ffmpeg)
    raise FileNotFoundError("未找到 FFmpeg。")


def hidden_process_options() -> dict:
    if os.name != "nt":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": startupinfo,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    }


def probe_media_duration(
    ffmpeg: Path,
    media: Path,
    timeout: float = 20.0,
) -> float | None:
    if not media.is_file():
        raise FileNotFoundError(f"媒体文件不存在: {media}")

    if media.suffix.lower() in {".wav", ".wave"}:
        try:
            with wave.open(str(media), "rb") as wav_file:
                frame_rate = wav_file.getframerate()
                frame_count = wav_file.getnframes()
            if frame_rate > 0 and frame_count > 0:
                return frame_count / frame_rate
        except (OSError, EOFError, wave.Error):
            pass

    completed = subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-nostdin",
            "-i",
            str(media),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        **hidden_process_options(),
    )
    match = MEDIA_DURATION_PATTERN.search(completed.stderr or "")
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
