from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import sherpa_onnx


SAMPLE_RATE = 16000
VAD_WINDOW_SIZE = 512


@dataclass
class SpeechSegment:
    samples: np.ndarray
    start: float
    end: float


class SileroVadSegmenter:
    def __init__(
        self,
        model_path: Path,
        threshold: float,
        min_speech_duration: float,
        min_silence_duration: float,
        max_speech_duration: float,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"缺少 Silero VAD 模型: {model_path}")

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(model_path)
        config.silero_vad.threshold = threshold
        config.silero_vad.min_speech_duration = min_speech_duration
        config.silero_vad.min_silence_duration = min_silence_duration
        config.silero_vad.max_speech_duration = max_speech_duration
        config.silero_vad.window_size = VAD_WINDOW_SIZE
        config.sample_rate = SAMPLE_RATE
        config.num_threads = 1
        config.provider = "cpu"
        config.debug = False
        self._vad = sherpa_onnx.VoiceActivityDetector(
            config,
            buffer_size_in_seconds=60,
        )
        self._remainder = np.empty(0, dtype=np.float32)

    def _drain(self) -> Iterator[SpeechSegment]:
        while not self._vad.empty():
            segment = self._vad.front
            samples = np.array(
                segment.samples,
                dtype=np.float32,
                copy=True,
            )
            start_sample = max(0, int(segment.start))
            self._vad.pop()
            if samples.size == 0:
                continue
            start = start_sample / SAMPLE_RATE
            yield SpeechSegment(
                samples=samples,
                start=start,
                end=start + samples.size / SAMPLE_RATE,
            )

    def accept(self, samples: np.ndarray) -> Iterator[SpeechSegment]:
        if samples.size:
            self._remainder = np.concatenate(
                (self._remainder, samples.astype(np.float32, copy=False))
            )
        while self._remainder.size >= VAD_WINDOW_SIZE:
            window = self._remainder[:VAD_WINDOW_SIZE]
            self._remainder = self._remainder[VAD_WINDOW_SIZE:]
            self._vad.accept_waveform(window)
            yield from self._drain()

    def finish(self) -> Iterator[SpeechSegment]:
        if self._remainder.size:
            window = np.zeros(VAD_WINDOW_SIZE, dtype=np.float32)
            window[: self._remainder.size] = self._remainder
            self._vad.accept_waveform(window)
            self._remainder = np.empty(0, dtype=np.float32)
            yield from self._drain()
        self._vad.flush()
        yield from self._drain()
