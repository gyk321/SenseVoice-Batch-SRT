from __future__ import annotations

import multiprocessing
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

from .batch_config import BatchConfig
from .exclusive_worker import worker_main
from .resources import find_ffmpeg
from .srt_output import is_valid_srt, remove_stale_temporary, srt_paths


SUPPORTED_EXTENSIONS = {
    ".aac",
    ".avi",
    ".flac",
    ".flv",
    ".m4a",
    ".mkv",
    ".mov",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".ogg",
    ".ts",
    ".wav",
    ".wave",
    ".webm",
    ".wmv",
}


@dataclass
class BatchItemResult:
    source: Path
    srt: Path | None = None
    state: str = "等待中"
    error: str | None = None
    attempts: int = 1
    cue_count: int = 0
    duration: float = 0.0
    elapsed: float = 0.0
    asr_seconds: float = 0.0
    rtf: float = 0.0
    asr_rtf: float = 0.0


@dataclass
class PipelineTask:
    row_id: int
    source: Path
    attempt: int = 0
    stage: str = "等待中"


class ExclusiveBatchProcessor:
    def __init__(
        self,
        root: Path,
        config: BatchConfig,
        cancel_event: threading.Event,
        log_callback: Callable[[str], None],
        status_callback: Callable[[int, str, str], None],
        result_callback: Callable[[int, BatchItemResult], None],
        idle_grace_seconds: float = 1.5,
    ) -> None:
        self.root = Path(root).resolve()
        self.config = config.normalize()
        self.cancel_event = cancel_event
        self.log = log_callback
        self.status = status_callback
        self.result_callback = result_callback
        self.idle_grace_seconds = idle_grace_seconds

        self._lock = threading.RLock()
        self._tasks: dict[int, PipelineTask] = {}
        self._registered_ids: set[int] = set()
        self._terminal_ids: set[int] = set()
        self._accepting = False
        self._pending_count = 0
        self._idle_since: float | None = None
        self.results: dict[int, BatchItemResult] = {}
        self.fatal_error: str | None = None

        self._mp_context = multiprocessing.get_context("spawn")
        self.task_queue = None
        self.event_queue = None
        self.worker_cancel = None
        self.worker_processes: list[multiprocessing.Process] = []

    def _set_status(self, row_id: int, state: str, stage: str) -> None:
        task = self._tasks.get(row_id)
        if task is not None and state != "失败":
            task.stage = stage
        try:
            self.status(row_id, state, stage)
        except Exception:
            self.log(f"状态回调异常:\n{traceback.format_exc()}")

    def _append_error_log(
        self,
        task: PipelineTask,
        error: str,
        traceback_text: str,
        stderr_tail: list[str],
    ) -> None:
        log_path = self.config.error_log_path
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with log_path.open("a", encoding="utf-8", newline="\n") as file:
                    file.write(
                        f"\n[{datetime.now().isoformat(timespec='seconds')}] "
                        f"{task.source}\n"
                    )
                    file.write(f"{error}\n")
                    if stderr_tail:
                        file.write("FFmpeg stderr tail:\n")
                        file.write("\n".join(stderr_tail[-40:]))
                        file.write("\n")
                    if traceback_text:
                        file.write(traceback_text.rstrip())
                        file.write("\n")
        except OSError as exc:
            self.log(f"写入 batch_errors.log 失败: {exc}")

    def _finish(
        self,
        task: PipelineTask,
        state: str,
        *,
        error: str | None = None,
        srt: Path | None = None,
        cue_count: int = 0,
        duration: float = 0.0,
        elapsed: float = 0.0,
        asr_seconds: float = 0.0,
        rtf: float = 0.0,
        asr_rtf: float = 0.0,
        stage: str | None = None,
    ) -> None:
        with self._lock:
            if task.row_id in self._terminal_ids:
                return
            self._terminal_ids.add(task.row_id)
            self._pending_count = max(0, self._pending_count - 1)
            if self._pending_count == 0:
                self._idle_since = time.monotonic()
            result = BatchItemResult(
                source=task.source,
                srt=srt,
                state=state,
                error=error,
                attempts=task.attempt + 1,
                cue_count=cue_count,
                duration=duration,
                elapsed=elapsed,
                asr_seconds=asr_seconds,
                rtf=rtf,
                asr_rtf=asr_rtf,
            )
            self.results[task.row_id] = result

        terminal_stage = stage or task.stage
        if state == "完成":
            terminal_stage = "完成"
        elif state == "已取消":
            terminal_stage = "已取消"
        self._set_status(task.row_id, state, terminal_stage)
        try:
            self.result_callback(task.row_id, result)
        except Exception:
            self.log(f"结果回调异常:\n{traceback.format_exc()}")

    def _skip_or_dispatch(self, task: PipelineTask) -> None:
        remove_stale_temporary(task.source)
        final_path, _temporary = srt_paths(task.source)
        if not self.config.force and is_valid_srt(final_path):
            self.log(f"[SKIP] {task.source} -> {final_path}")
            self._finish(
                task,
                "已跳过",
                srt=final_path,
                stage="已有有效 SRT",
            )
            return

        self.task_queue.put(
            {
                "id": task.row_id,
                "source": str(task.source),
            }
        )
        self._set_status(
            task.row_id,
            "等待中",
            "等待工作进程",
        )

    def add_items(self, items: Iterable[tuple[int, Path]]) -> int:
        added = 0
        with self._lock:
            if not self._accepting:
                return 0
            for row_id, source in items:
                if row_id in self._registered_ids:
                    continue
                task = PipelineTask(
                    row_id=row_id,
                    source=Path(source).resolve(),
                )
                self._registered_ids.add(row_id)
                self._tasks[row_id] = task
                self._pending_count += 1
                self._idle_since = None
                self._skip_or_dispatch(task)
                added += 1
        if added:
            self.log(f"加入队列 {added} 个文件。")
        return added

    def _retry_or_fail(self, task: PipelineTask, event: dict) -> None:
        error = event.get("error") or "未知错误"
        traceback_text = event.get("traceback") or ""
        stderr_tail = list(event.get("stderr_tail") or [])
        self._append_error_log(task, error, traceback_text, stderr_tail)
        self.log(f"{task.source.name} 失败: {error}")

        if (
            not self.cancel_event.is_set()
            and task.attempt < self.config.max_retries
        ):
            task.attempt += 1
            self._set_status(
                task.row_id,
                "等待中",
                f"失败重试 {task.attempt}/{self.config.max_retries}",
            )
            remove_stale_temporary(task.source)
            self.task_queue.put(
                {
                    "id": task.row_id,
                    "source": str(task.source),
                }
            )
            return

        state = "已取消" if self.cancel_event.is_set() else "失败"
        self._finish(task, state, error=error, stage=task.stage)

    def _handle_event(self, event: dict) -> None:
        event_type = event.get("type")
        task_id = event.get("task_id")
        task = self._tasks.get(task_id)

        if event_type in {"worker_ready", "worker_stopped"}:
            worker_id = event.get("worker_id")
            if event_type == "worker_ready":
                self.log(
                    f"工作进程 {worker_id} 已加载模型"
                    f"（OMP={event.get('omp_num_threads')}，"
                    f"ORT={event.get('ort_num_threads')}）。"
                )
            return
        if event_type == "worker_fatal":
            self.fatal_error = event.get("error") or "工作进程启动失败"
            self.log(f"工作进程启动失败:\n{self.fatal_error}")
            return
        if event_type == "log":
            self.log(str(event.get("message") or ""))
            return
        if task is None:
            return

        if event_type == "started":
            self._set_status(task.row_id, "处理中", "工作进程已接手")
        elif event_type == "status":
            self._set_status(
                task.row_id,
                "处理中",
                str(event.get("stage") or "处理中"),
            )
        elif event_type == "progress":
            processed = float(event.get("processed_seconds") or 0.0)
            stage = f"{task.stage}（已处理 {processed:.0f} 秒）"
            self.status(task.row_id, "处理中", stage)
        elif event_type == "completed":
            self.log(
                f"完成: {task.source.name}，字幕 {event.get('cue_count', 0)} 条，"
                f"耗时 {float(event.get('elapsed', 0.0)):.1f} 秒，"
                f"RTF {float(event.get('rtf', 0.0)):.2f}x。"
            )
            self._finish(
                task,
                "完成",
                srt=Path(event["srt"]),
                cue_count=int(event.get("cue_count") or 0),
                duration=float(event.get("duration") or 0.0),
                elapsed=float(event.get("elapsed") or 0.0),
                asr_seconds=float(event.get("asr_seconds") or 0.0),
                rtf=float(event.get("rtf") or 0.0),
                asr_rtf=float(event.get("asr_rtf") or 0.0),
            )
        elif event_type == "failed":
            self._retry_or_fail(task, event)
        elif event_type == "cancelled":
            self._finish(
                task,
                "已取消",
                error=event.get("reason"),
                stage="已取消",
            )

    def _start_workers(self, ffmpeg: Path) -> None:
        worker_config = self.config.to_dict()
        for worker_id in range(1, self.config.workers + 1):
            process = self._mp_context.Process(
                target=worker_main,
                args=(
                    worker_id,
                    worker_config,
                    str(ffmpeg),
                    self.task_queue,
                    self.event_queue,
                    self.worker_cancel,
                ),
                name=f"sensevoice-worker-{worker_id}",
                daemon=True,
            )
            process.start()
            self.worker_processes.append(process)

    def run(
        self,
        initial_items: Iterable[tuple[int, Path]],
    ) -> dict[int, BatchItemResult]:
        batch_started = time.perf_counter()
        self.task_queue = self._mp_context.Queue()
        self.event_queue = self._mp_context.Queue()
        self.worker_cancel = self._mp_context.Event()
        with self._lock:
            self._accepting = True
            self._idle_since = None

        self.add_items(initial_items)
        workers_started = False

        try:
            while True:
                if self.cancel_event.is_set():
                    self.worker_cancel.set()
                if self.fatal_error:
                    break

                try:
                    event = self.event_queue.get(timeout=0.2)
                except queue.Empty:
                    event = None
                if event is not None:
                    try:
                        self._handle_event(event)
                    except Exception:
                        self.fatal_error = traceback.format_exc()
                        self.log(f"处理工作进程事件失败:\n{self.fatal_error}")
                    continue

                with self._lock:
                    pending = self._pending_count
                    if pending > 0 and not workers_started:
                        ffmpeg = find_ffmpeg(self.root)
                        self._start_workers(ffmpeg)
                        workers_started = True
                        self.log(
                            f"纯 CPU 模式：workers={self.config.workers}，"
                            f"每路 {self.config.num_threads} 线程，"
                            f"批大小 {self.config.batch_size}，"
                            f"FFmpeg 线程 {self.config.ffmpeg_threads}。"
                        )
                    if pending == 0:
                        now = time.monotonic()
                        if self._idle_since is None:
                            self._idle_since = now
                        if now - self._idle_since >= self.idle_grace_seconds:
                            self._accepting = False
                            break

                if workers_started:
                    alive = [
                        process
                        for process in self.worker_processes
                        if process.is_alive()
                    ]
                    if len(alive) < self.config.workers:
                        self.fatal_error = "工作进程异常退出，批次已安全中止。"
                        break
        finally:
            if self.fatal_error:
                with self._lock:
                    self._accepting = False
                for task in list(self._tasks.values()):
                    if task.row_id not in self._terminal_ids:
                        self._append_error_log(
                            task,
                            self.fatal_error,
                            "",
                            [],
                        )
                        self._finish(
                            task,
                            "失败",
                            error=self.fatal_error,
                            stage="工作进程",
                        )

            self.worker_cancel.set()
            for _process in self.worker_processes:
                try:
                    self.task_queue.put_nowait(None)
                except (queue.Full, ValueError, OSError):
                    pass
            for process in self.worker_processes:
                process.join(timeout=15)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)

            for process in self.worker_processes:
                process.close()
            self.worker_processes.clear()
            self.task_queue.close()
            self.event_queue.close()
            with self._lock:
                self._accepting = False

        values = list(self.results.values())
        completed = sum(item.state == "完成" for item in values)
        skipped = sum(item.state == "已跳过" for item in values)
        failed = sum(item.state == "失败" for item in values)
        cancelled = sum(item.state == "已取消" for item in values)
        self.log(
            f"整批汇总：成功 {completed}，跳过 {skipped}，失败 {failed}，"
            f"取消 {cancelled}，总墙钟 "
            f"{time.perf_counter() - batch_started:.2f} 秒。"
        )
        return dict(self.results)
