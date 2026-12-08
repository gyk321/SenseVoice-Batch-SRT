from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_BATCH_SIZE = 8
DEFAULT_VAD_THRESHOLD = 0.58
DEFAULT_VAD_MIN_SPEECH_DURATION = 0.25
DEFAULT_VAD_MIN_SILENCE_DURATION = 0.4
DEFAULT_VAD_MAX_SPEECH_DURATION = 20.0


def application_dir(root: Path) -> Path:
    """Return the directory that should receive user-visible runtime files."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(root).resolve()


@dataclass
class BatchConfig:
    model_path: Path
    tokens_path: Path
    vad_model_path: Path
    error_log_path: Path
    workers: int = 1
    num_threads: int = 4
    ffmpeg_threads: int = 2
    batch_size: int = DEFAULT_BATCH_SIZE
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    vad_min_speech_duration: float = DEFAULT_VAD_MIN_SPEECH_DURATION
    vad_min_silence_duration: float = DEFAULT_VAD_MIN_SILENCE_DURATION
    vad_max_speech_duration: float = DEFAULT_VAD_MAX_SPEECH_DURATION
    pcm_block_seconds: float = 0.5
    language: str = "中文"
    force: bool = False
    max_retries: int = 1

    def normalize(self) -> "BatchConfig":
        self.workers = max(1, min(2, int(self.workers)))
        expected_threads = 4 if self.workers == 1 else 2
        expected_ffmpeg_threads = 2 if self.workers == 1 else 1
        self.num_threads = expected_threads
        self.ffmpeg_threads = expected_ffmpeg_threads
        self.batch_size = max(4, min(16, int(self.batch_size)))
        self.vad_threshold = max(0.50, min(0.65, float(self.vad_threshold)))
        self.vad_min_speech_duration = max(
            0.05,
            float(self.vad_min_speech_duration),
        )
        self.vad_min_silence_duration = max(
            0.05,
            float(self.vad_min_silence_duration),
        )
        self.vad_max_speech_duration = max(
            self.vad_min_speech_duration,
            min(28.0, float(self.vad_max_speech_duration)),
        )
        self.pcm_block_seconds = max(0.1, min(2.0, float(self.pcm_block_seconds)))
        self.max_retries = max(0, min(3, int(self.max_retries)))
        self.model_path = self.model_path.resolve()
        self.tokens_path = self.tokens_path.resolve()
        self.vad_model_path = self.vad_model_path.resolve()
        self.error_log_path = self.error_log_path.resolve()
        return self

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in (
            "model_path",
            "tokens_path",
            "vad_model_path",
            "error_log_path",
        ):
            data[key] = str(data[key])
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        root: Path,
    ) -> "BatchConfig":
        base = default_batch_config(root)
        for key, value in data.items():
            if not hasattr(base, key):
                continue
            if key in {
                "model_path",
                "tokens_path",
                "vad_model_path",
                "error_log_path",
            }:
                setattr(base, key, Path(value).expanduser())
            else:
                setattr(base, key, value)
        return base.normalize()


def default_batch_config(root: Path) -> BatchConfig:
    root = Path(root).resolve()
    app_dir = application_dir(root)
    return BatchConfig(
        model_path=root / "assets" / "sensevoice" / "model.int8.onnx",
        tokens_path=root / "assets" / "sensevoice" / "tokens.txt",
        vad_model_path=root / "assets" / "vad" / "silero_vad.onnx",
        error_log_path=app_dir / "batch_errors.log",
    ).normalize()


def load_batch_config(
    root: Path,
    path: Path | None = None,
) -> BatchConfig:
    config_path = (
        Path(path).expanduser().resolve()
        if path is not None
        else (application_dir(Path(root)) / "batch_config.json")
    )
    if not config_path.is_file():
        return default_batch_config(root)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("batch_config.json 顶层必须是 JSON 对象。")
    return BatchConfig.from_dict(data, root)
