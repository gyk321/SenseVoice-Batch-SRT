from __future__ import annotations

import os
import traceback
from pathlib import Path


def worker_main(
    worker_id: int,
    config: dict,
    ffmpeg: str,
    task_queue,
    event_queue,
    cancel_event,
) -> None:
    thread_count = str(int(config["num_threads"]))
    os.environ["OMP_NUM_THREADS"] = thread_count
    os.environ["ORT_NUM_THREADS"] = thread_count

    try:
        from .streaming_media import ProcessingCancelled
        from .worker_pipeline import ExclusiveAsrWorker

        worker = ExclusiveAsrWorker(
            config=config,
            ffmpeg=Path(ffmpeg),
            event_sender=event_queue.put,
        )
        worker.warm_up()
    except Exception:
        event_queue.put(
            {
                "type": "worker_fatal",
                "worker_id": worker_id,
                "error": traceback.format_exc(),
            }
        )
        return

    event_queue.put(
        {
            "type": "worker_ready",
            "worker_id": worker_id,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "ort_num_threads": os.environ.get("ORT_NUM_THREADS"),
        }
    )
    try:
        while True:
            task = task_queue.get()
            if task is None:
                break
            task_id = int(task["id"])
            if cancel_event.is_set():
                event_queue.put(
                    {
                        "type": "cancelled",
                        "task_id": task_id,
                        "reason": "队列已停止",
                    }
                )
                continue

            event_queue.put({"type": "started", "task_id": task_id})
            try:
                worker.process(task, cancel_event)
            except ProcessingCancelled as exc:
                event_queue.put(
                    {
                        "type": "cancelled",
                        "task_id": task_id,
                        "reason": str(exc),
                    }
                )
            except Exception as exc:
                stderr_tail = getattr(exc, "stderr_tail", [])
                event_queue.put(
                    {
                        "type": "failed",
                        "task_id": task_id,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                        "stderr_tail": list(stderr_tail),
                    }
                )
    finally:
        worker.cleanup()
        event_queue.put({"type": "worker_stopped", "worker_id": worker_id})
