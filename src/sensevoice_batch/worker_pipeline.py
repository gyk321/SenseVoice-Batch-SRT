from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterator

from .postprocess import (
    apply_postprocess_rules,
    load_postprocess_rules,
)
from .sensevoice_backend import DecodedSpeech, SenseVoiceEngine
from .srt_output import (
    AtomicSrtWriter,
    clean_caption_text,
    has_visible_text,
    srt_paths,
)
from .streaming_media import iter_media_pcm
from .vad_segmenter import SileroVadSegmenter, SpeechSegment


PUNCTUATION = set("，。！？；,.!?;")
PAUSE_THRESHOLD = 0.4
LONG_PAUSE_THRESHOLD = 1.0
MAX_CHARS_PER_CUE = 30


def _decoded_pairs(decoded: DecodedSpeech) -> list[tuple[str, float]]:
    pairs: list[tuple[str, float]] = []
    for token, timestamp in zip(decoded.tokens, decoded.token_timestamps):
        cleaned = clean_caption_text(token)
        if cleaned:
            pairs.append((cleaned, decoded.start + float(timestamp)))
    if pairs:
        return pairs

    text = clean_caption_text(decoded.text)
    if not text:
        return []
    duration = max(0.1, decoded.end - decoded.start)
    return [
        (character, decoded.start + duration * index / len(text))
        for index, character in enumerate(text)
    ]


def iter_decoded_cues(
    decoded: DecodedSpeech,
) -> Iterator[tuple[float, float, str]]:
    pairs = _decoded_pairs(decoded)
    if not pairs:
        return

    current: list[str] = []
    current_start = pairs[0][1]
    pending: tuple[float, float, str] | None = None
    for index, (token, timestamp) in enumerate(pairs):
        current.append(token)
        is_last = index == len(pairs) - 1
        pause = (
            pairs[index + 1][1] - timestamp
            if not is_last
            else 0.0
        )
        should_break = (
            token[-1:] in PUNCTUATION
            or is_last
            or len("".join(current)) >= MAX_CHARS_PER_CUE
            or (
                len(current) >= 5
                and pause > PAUSE_THRESHOLD
            )
            or pause > LONG_PAUSE_THRESHOLD
        )
        if not should_break:
            continue

        content = clean_caption_text("".join(current))
        if content:
            if is_last:
                end = min(decoded.end, timestamp + 0.5)
            else:
                end = min(
                    decoded.end,
                    timestamp + 0.5,
                    pairs[index + 1][1],
                )
            cue_start = current_start
            cue_end = max(cue_start + 0.05, end)
            if has_visible_text(content):
                if pending is not None:
                    yield pending
                pending = (cue_start, cue_end, content)
            elif pending is not None:
                pending = (
                    pending[0],
                    max(pending[1], cue_end),
                    pending[2] + content,
                )

        if not is_last:
            current = []
            current_start = pairs[index + 1][1]
    if pending is not None:
        yield pending


class ExclusiveAsrWorker:
    def __init__(
        self,
        config: dict,
        ffmpeg: Path,
        event_sender: Callable[[dict], None],
    ) -> None:
        self.config = config
        self.ffmpeg = Path(ffmpeg)
        self.emit = event_sender
        self.engine = SenseVoiceEngine(
            model_path=Path(config["model_path"]),
            tokens_path=Path(config["tokens_path"]),
            log_callback=lambda text: event_sender(
                {"type": "log", "message": text}
            ),
            num_threads=int(config["num_threads"]),
            language=config.get("language"),
        )
        self.postprocess_rules = load_postprocess_rules(
            config.get("postprocess_rules_path")
        )
        if self.postprocess_rules:
            self.emit(
                {
                    "type": "log",
                    "message": (
                        "已加载 "
                        f"{len(self.postprocess_rules)} 条后处理规则。"
                    ),
                }
            )

    def warm_up(self) -> None:
        self.engine._load()

    def cleanup(self) -> None:
        self.engine.cleanup()

    def process(
        self,
        task: dict,
        cancel_event,
    ) -> None:
        source = Path(task["source"])
        task_id = int(task["id"])
        duration = task.get("duration")
        hard_max_speech = self.config.get(
            "hard_max_speech_duration"
        )
        final_path, _temporary_path = srt_paths(source)
        writer = AtomicSrtWriter(source)
        vad = SileroVadSegmenter(
            model_path=Path(self.config["vad_model_path"]),
            threshold=float(self.config["vad_threshold"]),
            min_speech_duration=float(
                self.config["vad_min_speech_duration"]
            ),
            min_silence_duration=float(
                self.config["vad_min_silence_duration"]
            ),
            max_speech_duration=float(
                self.config["vad_max_speech_duration"]
            ),
            hard_max_speech_duration=(
                float(hard_max_speech)
                if hard_max_speech is not None
                else None
            ),
        )
        batch_size = int(self.config["batch_size"])
        segment_batch: list[SpeechSegment] = []
        cue_count = 0
        asr_seconds = 0.0
        processed_samples = 0
        next_progress = 0.0
        started = time.perf_counter()

        def emit_status(stage: str, **extra) -> None:
            self.emit(
                {
                    "type": "status",
                    "task_id": task_id,
                    "stage": stage,
                    **extra,
                }
            )

        def emit_progress() -> None:
            nonlocal next_progress
            processed_seconds = processed_samples / 16000.0
            if processed_seconds < next_progress:
                return
            next_progress = processed_seconds + 15.0
            percent = (
                min(99.0, processed_seconds / duration * 100.0)
                if duration and float(duration) > 0
                else None
            )
            self.emit(
                {
                    "type": "progress",
                    "task_id": task_id,
                    "processed_seconds": processed_seconds,
                    "duration": duration,
                    "percent": percent,
                }
            )

        def flush_batch() -> None:
            nonlocal asr_seconds, cue_count
            if not segment_batch:
                return
            emit_status(
                f"SenseVoice 批量转写（{len(segment_batch)} 段）"
            )
            batch_started = time.perf_counter()
            decoded_batch = self.engine.decode_batch(segment_batch)
            asr_seconds += time.perf_counter() - batch_started
            for decoded in decoded_batch:
                for start, end, text in iter_decoded_cues(decoded):
                    text = apply_postprocess_rules(
                        text,
                        self.postprocess_rules,
                    )
                    if writer.add_cue(start, end, text):
                        cue_count += 1
            segment_batch.clear()

        try:
            with writer:
                emit_status("FFmpeg 流式读取")
                for block in iter_media_pcm(
                    ffmpeg=self.ffmpeg,
                    source=source,
                    ffmpeg_threads=int(self.config["ffmpeg_threads"]),
                    block_seconds=float(self.config["pcm_block_seconds"]),
                    cancel_event=cancel_event,
                    dynaudnorm=bool(
                        self.config.get("dynaudnorm", False)
                    ),
                ):
                    processed_samples += block.size
                    for segment in vad.accept(block):
                        segment_batch.append(segment)
                        if len(segment_batch) >= batch_size:
                            flush_batch()
                    emit_progress()

                emit_status("VAD 流尾排空")
                for segment in vad.finish():
                    segment_batch.append(segment)
                    if len(segment_batch) >= batch_size:
                        flush_batch()
                flush_batch()

                emit_status("SRT 原子写入")
                committed = writer.commit()
                if not committed.is_file():
                    raise RuntimeError("SRT 原子写入失败。")

            elapsed = time.perf_counter() - started
            actual_duration = processed_samples / 16000.0
            self.emit(
                {
                    "type": "completed",
                    "task_id": task_id,
                    "srt": str(final_path),
                    "cue_count": cue_count,
                    "duration": actual_duration,
                    "elapsed": elapsed,
                    "asr_seconds": asr_seconds,
                    "rtf": (
                        actual_duration / elapsed
                        if elapsed > 0
                        else 0.0
                    ),
                    "asr_rtf": (
                        actual_duration / asr_seconds
                        if asr_seconds > 0
                        else 0.0
                    ),
                }
            )
        except Exception:
            writer.abort()
            raise
