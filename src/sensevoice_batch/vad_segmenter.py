from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import sherpa_onnx


SAMPLE_RATE = 16000
VAD_WINDOW_SIZE = 512
HARD_CUT_SEARCH_SECONDS = 4.0
HARD_CUT_ENERGY_WINDOW_SECONDS = 0.1
HARD_CUT_STEP_SECONDS = 0.1


@dataclass
class SpeechSegment:
    samples: np.ndarray
    start: float
    end: float


def split_speech_segment(
    segment: SpeechSegment,
    hard_max_speech_duration: float | None,
    search_seconds: float = HARD_CUT_SEARCH_SECONDS,
    energy_window_seconds: float = HARD_CUT_ENERGY_WINDOW_SECONDS,
    step_seconds: float = HARD_CUT_STEP_SECONDS,
) -> list[SpeechSegment]:
    """Split one VAD segment without exceeding the application hard limit."""
    if (
        hard_max_speech_duration is None
        or hard_max_speech_duration <= 0
        or segment.samples.size == 0
    ):
        return [segment]

    max_samples = max(
        1,
        int(round(hard_max_speech_duration * SAMPLE_RATE)),
    )
    if segment.samples.size <= max_samples:
        return [segment]

    window_samples = max(
        1,
        min(
            int(round(energy_window_seconds * SAMPLE_RATE)),
            max_samples - 1,
        ),
    )
    step_samples = max(1, int(round(step_seconds * SAMPLE_RATE)))
    search_start = max(
        0,
        int(
            round(
                (hard_max_speech_duration - search_seconds)
                * SAMPLE_RATE
            )
        ),
    )
    search_end = max_samples - window_samples
    candidates = np.arange(
        search_start,
        search_end + 1,
        step_samples,
        dtype=np.int64,
    )
    if candidates.size == 0:
        candidates = np.array([max(1, search_end)], dtype=np.int64)

    squared = np.square(segment.samples, dtype=np.float32)
    prefix = np.empty(squared.size + 1, dtype=np.float64)
    prefix[0] = 0.0
    np.cumsum(squared, dtype=np.float64, out=prefix[1:])

    start_sample = max(0, int(round(segment.start * SAMPLE_RATE)))
    result: list[SpeechSegment] = []
    offset = 0
    while segment.samples.size - offset > max_samples:
        remaining_candidates = candidates[
            candidates + window_samples <= segment.samples.size - offset
        ]
        if remaining_candidates.size == 0:
            cut_sample = max_samples
        else:
            positions = remaining_candidates + offset
            energies = (
                prefix[positions + window_samples]
                - prefix[positions]
            ) / window_samples
            cut_sample = int(
                remaining_candidates[int(np.argmin(energies))]
            )
        cut_sample = max(1, min(max_samples, cut_sample))
        chunk = segment.samples[offset : offset + cut_sample]
        chunk_end_sample = start_sample + offset + chunk.size
        result.append(
            SpeechSegment(
                samples=chunk,
                start=(start_sample + offset) / SAMPLE_RATE,
                end=chunk_end_sample / SAMPLE_RATE,
            )
        )
        offset += cut_sample

    if offset < segment.samples.size:
        chunk = segment.samples[offset:]
        result.append(
            SpeechSegment(
                samples=chunk,
                start=(start_sample + offset) / SAMPLE_RATE,
                end=(start_sample + segment.samples.size) / SAMPLE_RATE,
            )
        )
    return result


class SileroVadSegmenter:
    def __init__(
        self,
        model_path: Path,
        threshold: float,
        min_speech_duration: float,
        min_silence_duration: float,
        max_speech_duration: float,
        hard_max_speech_duration: float | None = None,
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
        self.hard_max_speech_duration = hard_max_speech_duration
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
            yield from split_speech_segment(
                SpeechSegment(
                    samples=samples,
                    start=start,
                    end=start + samples.size / SAMPLE_RATE,
                ),
                self.hard_max_speech_duration,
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
