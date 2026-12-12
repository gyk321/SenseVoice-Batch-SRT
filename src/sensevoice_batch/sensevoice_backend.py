from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import sherpa_onnx

from .vad_segmenter import SpeechSegment


LANGUAGES = {
    None: "",
    "": "",
    "auto": "",
    "zh": "zh",
    "en": "en",
    "ja": "ja",
    "ko": "ko",
    "yue": "yue",
    "中文": "zh",
    "自动识别": "",
    "英文": "en",
    "日文": "ja",
    "粤语": "yue",
    "韩语": "ko",
}


@dataclass
class DecodedSpeech:
    start: float
    end: float
    text: str
    tokens: list[str]
    token_timestamps: list[float]


class SenseVoiceEngine:
    def __init__(
        self,
        model_path: Path,
        tokens_path: Path,
        log_callback,
        num_threads: int,
        language: str | None,
    ) -> None:
        self.model_path = Path(model_path)
        self.tokens_path = Path(tokens_path)
        self.log = log_callback
        self.num_threads = max(1, int(num_threads))
        self.language = self._language_code(language)
        self.recognizer = None

    @staticmethod
    def _language_code(language: str | None) -> str:
        value = LANGUAGES.get(language, language or "")
        return value if value in {"", "zh", "en", "ja", "ko", "yue"} else ""

    def _load(self):
        if self.recognizer is not None:
            return self.recognizer
        missing = [
            str(path)
            for path in (self.model_path, self.tokens_path)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "缺少 SenseVoice 模型文件:\n" + "\n".join(missing)
            )

        self.log(
            f"正在加载 {self.model_path.name}"
            f"（CPU，{self.num_threads} 线程）..."
        )
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(self.model_path),
            tokens=str(self.tokens_path),
            num_threads=self.num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            debug=False,
            provider="cpu",
            language=self.language,
            use_itn=True,
        )
        return self.recognizer

    def decode_batch(
        self,
        segments: list[SpeechSegment],
    ) -> list[DecodedSpeech]:
        if not segments:
            return []
        recognizer = self._load()
        streams = []
        for segment in segments:
            stream = recognizer.create_stream()
            stream.accept_waveform(16000, segment.samples)
            streams.append(stream)
        recognizer.decode_streams(streams)

        decoded: list[DecodedSpeech] = []
        for segment, stream in zip(segments, streams):
            result = stream.result
            decoded.append(
                DecodedSpeech(
                    start=segment.start,
                    end=segment.end,
                    text=result.text or "",
                    tokens=list(result.tokens or []),
                    token_timestamps=list(result.timestamps or []),
                )
            )
        return decoded

    def cleanup(self) -> None:
        self.recognizer = None
