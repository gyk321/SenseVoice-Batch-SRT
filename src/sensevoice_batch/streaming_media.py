from __future__ import annotations

import os
import subprocess
import threading
import wave
from collections import deque
from pathlib import Path
from typing import Iterator

import numpy as np


SAMPLE_RATE = 16000
PCM_DTYPE = np.dtype("<i2")
PCM_BYTES_PER_SECOND = SAMPLE_RATE * PCM_DTYPE.itemsize
BASE_AUDIO_FILTER = (
    "aresample=async=1000,"
    "highpass=f=100,"
    "lowpass=f=7500"
)
OUTDOOR_FILTER = f"{BASE_AUDIO_FILTER},dynaudnorm"


def build_audio_filter(dynaudnorm: bool) -> str:
    if dynaudnorm:
        return f"{BASE_AUDIO_FILTER},dynaudnorm"
    return BASE_AUDIO_FILTER


class ProcessingCancelled(RuntimeError):
    pass


class FFmpegStreamError(RuntimeError):
    def __init__(self, message: str, stderr_tail: list[str]) -> None:
        super().__init__(message)
        self.stderr_tail = stderr_tail


class CompatibleWavError(RuntimeError):
    pass


def _hidden_process_options() -> dict:
    if os.name != "nt":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": startupinfo,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    }


def _normalize_pcm(raw: bytes) -> np.ndarray:
    if len(raw) % PCM_DTYPE.itemsize:
        raw = raw[: -(len(raw) % PCM_DTYPE.itemsize)]
    integers = np.frombuffer(raw, dtype=PCM_DTYPE)
    return integers.astype(np.float32) / np.float32(32768.0)


def _drain_stderr(stream, lines: deque[str]) -> None:
    assert stream is not None
    try:
        while True:
            raw_line = stream.readline()
            if not raw_line:
                break
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8", errors="replace")
            line = raw_line.strip()
            if line:
                lines.append(line)
    except (OSError, ValueError):
        pass


def _terminate_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)


def iter_ffmpeg_pcm(
    ffmpeg: Path,
    source: Path,
    ffmpeg_threads: int,
    block_seconds: float,
    cancel_event,
    dynaudnorm: bool = False,
) -> Iterator[np.ndarray]:
    block_bytes = max(
        PCM_DTYPE.itemsize,
        int(round(PCM_BYTES_PER_SECOND * block_seconds)),
    )
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-threads",
        str(ffmpeg_threads),
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-filter_threads",
        str(ffmpeg_threads),
        "-af",
        build_audio_filter(dynaudnorm),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-threads",
        str(ffmpeg_threads),
        "pipe:1",
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        **_hidden_process_options(),
    )
    assert process.stdout is not None
    assert process.stderr is not None
    stderr_lines: deque[str] = deque(maxlen=80)
    stderr_thread = threading.Thread(
        target=_drain_stderr,
        args=(process.stderr, stderr_lines),
        name="ffmpeg-stderr",
        daemon=True,
    )
    stderr_thread.start()
    pending = bytearray()

    try:
        while True:
            if cancel_event.is_set():
                raise ProcessingCancelled("用户已停止当前文件。")
            chunk = process.stdout.read(block_bytes)
            if not chunk:
                break
            pending.extend(chunk)
            while len(pending) >= block_bytes:
                raw = bytes(pending[:block_bytes])
                del pending[:block_bytes]
                yield _normalize_pcm(raw)
        if pending:
            yield _normalize_pcm(bytes(pending))

        return_code = process.wait()
        stderr_thread.join(timeout=2)
        if return_code != 0:
            tail = list(stderr_lines)
            detail = tail[-1] if tail else "无 FFmpeg 错误输出"
            raise FFmpegStreamError(
                f"FFmpeg 解码失败，退出码 {return_code}: {detail}",
                tail,
            )
    except ProcessingCancelled:
        _terminate_process(process)
        raise
    except Exception:
        _terminate_process(process)
        raise
    finally:
        try:
            process.stdout.close()
        except OSError:
            pass
        stderr_thread.join(timeout=2)
        if stderr_thread.is_alive():
            try:
                process.stderr.close()
            except OSError:
                pass
            stderr_thread.join(timeout=2)


def iter_compatible_wav_pcm(
    source: Path,
    block_seconds: float,
    cancel_event,
) -> Iterator[np.ndarray]:
    block_frames = max(
        1,
        int(round(SAMPLE_RATE * block_seconds)),
    )
    try:
        wav_file = wave.open(str(source), "rb")
    except (OSError, EOFError, wave.Error) as exc:
        raise CompatibleWavError(str(exc)) from exc

    with wav_file:
        if (
            wav_file.getframerate() != SAMPLE_RATE
            or wav_file.getnchannels() != 1
            or wav_file.getsampwidth() != PCM_DTYPE.itemsize
        ):
            raise CompatibleWavError(
                "WAV 不是 16 kHz、单声道、16-bit PCM，改用 FFmpeg 流。"
            )
        while True:
            if cancel_event.is_set():
                raise ProcessingCancelled("用户已停止当前文件。")
            raw = wav_file.readframes(block_frames)
            if not raw:
                break
            yield _normalize_pcm(raw)


def iter_media_pcm(
    ffmpeg: Path,
    source: Path,
    ffmpeg_threads: int,
    block_seconds: float,
    cancel_event,
    dynaudnorm: bool = False,
) -> Iterator[np.ndarray]:
    yield from iter_ffmpeg_pcm(
        ffmpeg,
        source,
        ffmpeg_threads,
        block_seconds,
        cancel_event,
        dynaudnorm=dynaudnorm,
    )
