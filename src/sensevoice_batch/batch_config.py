from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_BATCH_SIZE = 8
DEFAULT_VAD_THRESHOLD = 0.58
DEFAULT_VAD_MIN_SPEECH_DURATION = 0.25
DEFAULT_VAD_MIN_SILENCE_DURATION = 0.4
DEFAULT_VAD_MAX_SPEECH_DURATION = 20.0
DEFAULT_HARD_MAX_SPEECH_DURATION = 15.0
DEFAULT_LANGUAGE = "zh"
DEFAULT_DYNAUDNORM = False

LANGUAGE_ALIASES = {
    "": "auto",
    "auto": "auto",
    "自动识别": "auto",
    "zh": "zh",
    "中文": "zh",
    "en": "en",
    "英文": "en",
    "ja": "ja",
    "日文": "ja",
    "ko": "ko",
    "韩语": "ko",
    "yue": "yue",
    "粤语": "yue",
}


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
    hard_max_speech_duration: float | None = (
        DEFAULT_HARD_MAX_SPEECH_DURATION
    )
    pcm_block_seconds: float = 0.5
    language: str = DEFAULT_LANGUAGE
    dynaudnorm: bool = DEFAULT_DYNAUDNORM
    postprocess_rules_path: Path | None = None
    candidate_target_words: list[str] = field(default_factory=list)
    candidate_auto_merge: bool = False
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout: float = 45.0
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
        if self.hard_max_speech_duration is None:
            self.hard_max_speech_duration = None
        else:
            hard_max = float(self.hard_max_speech_duration)
            self.hard_max_speech_duration = (
                None
                if hard_max <= 0
                else max(5.0, min(60.0, hard_max))
            )
        self.pcm_block_seconds = max(0.1, min(2.0, float(self.pcm_block_seconds)))
        language_value = str(self.language or "").strip().lower()
        normalized_language = LANGUAGE_ALIASES.get(language_value)
        if normalized_language is None:
            raise ValueError(
                f"不支持的 language: {language_value!r}；"
                "可用值包括 zh、auto、en、ja、ko、yue。"
            )
        self.language = normalized_language
        if isinstance(self.dynaudnorm, str):
            dynaudnorm = self.dynaudnorm.strip().lower()
            if dynaudnorm not in {"true", "false"}:
                raise ValueError(
                    "dynaudnorm 必须是布尔值或 true/false 字符串。"
                )
            self.dynaudnorm = dynaudnorm == "true"
        else:
            self.dynaudnorm = bool(self.dynaudnorm)
        self.max_retries = max(0, min(3, int(self.max_retries)))
        self.model_path = self.model_path.resolve()
        self.tokens_path = self.tokens_path.resolve()
        self.vad_model_path = self.vad_model_path.resolve()
        self.error_log_path = self.error_log_path.resolve()
        if self.postprocess_rules_path is not None:
            self.postprocess_rules_path = (
                self.postprocess_rules_path.resolve()
            )
        raw_target_words = self.candidate_target_words
        if isinstance(raw_target_words, str):
            raw_target_words = re.split(
                r"[,，]",
                raw_target_words,
            )
        self.candidate_target_words = list(
            dict.fromkeys(
                word.strip()
                for word in raw_target_words
                if isinstance(word, str) and word.strip()
            )
        )
        self.candidate_auto_merge = bool(self.candidate_auto_merge)
        self.llm_api_base = str(self.llm_api_base or "").strip()
        self.llm_api_key = str(self.llm_api_key or "").strip()
        self.llm_model = str(self.llm_model or "").strip()
        self.llm_timeout = max(
            5.0,
            min(300.0, float(self.llm_timeout)),
        )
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
        data["postprocess_rules_path"] = (
            str(self.postprocess_rules_path)
            if self.postprocess_rules_path is not None
            else None
        )
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        root: Path,
        base_directory: Path | None = None,
    ) -> "BatchConfig":
        base = default_batch_config(root)
        for key, value in data.items():
            if not hasattr(base, key):
                continue
            if key == "postprocess_rules_path":
                if value in (None, ""):
                    setattr(base, key, None)
                    continue
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = (base_directory or Path.cwd()) / path
                setattr(base, key, path)
                continue
            if key in {
                "model_path",
                "tokens_path",
                "vad_model_path",
                "error_log_path",
            }:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = (base_directory or Path.cwd()) / path
                setattr(base, key, path)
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
    return BatchConfig.from_dict(
        data,
        root,
        base_directory=config_path.parent,
    )
