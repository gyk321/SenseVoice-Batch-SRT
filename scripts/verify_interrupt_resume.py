from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import psutil


def terminate_tree(process: subprocess.Popen) -> None:
    parent = psutil.Process(process.pid)
    children = parent.children(recursive=True)
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        parent.kill()
    except psutil.NoSuchProcess:
        pass
    process.wait(timeout=10)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()

    executable = args.exe.resolve()
    source = args.source.resolve()
    final_srt = source.with_suffix(".srt")
    temporary = Path(f"{final_srt}.tmp")
    for path in (final_srt, temporary):
        path.unlink(missing_ok=True)

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    interrupted = subprocess.Popen(
        [
            str(executable),
            "--headless",
            "--workers",
            "1",
            "--force",
            str(source),
        ],
        creationflags=creationflags,
    )
    for _ in range(150):
        if temporary.is_file():
            break
        time.sleep(0.2)
    else:
        terminate_tree(interrupted)
        raise RuntimeError("中断测试未创建 .srt.tmp。")
    time.sleep(3)
    terminate_tree(interrupted)
    if not temporary.is_file():
        raise RuntimeError("强制终止后未保留 .srt.tmp，无法验证恢复清理。")

    resumed = subprocess.run(
        [
            str(executable),
            "--headless",
            "--workers",
            "1",
            str(source),
        ],
        creationflags=creationflags,
        timeout=600,
    )
    if resumed.returncode != 0:
        raise RuntimeError(f"重启续跑失败，退出码 {resumed.returncode}")
    if not final_srt.is_file() or temporary.exists():
        raise RuntimeError("重启续跑后 SRT 状态不正确。")

    metrics = source.parent / "skip-metrics.json"
    skipped = subprocess.run(
        [
            str(executable),
            "--headless",
            "--workers",
            "1",
            "--metrics-json",
            str(metrics),
            str(source),
        ],
        creationflags=creationflags,
        timeout=60,
    )
    if skipped.returncode != 0 or not metrics.is_file():
        raise RuntimeError("有效 SRT 跳过测试失败。")
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    state = next(iter(payload["results"].values()))["state"]
    if state != "已跳过":
        raise RuntimeError(f"预期已跳过，实际为 {state}")

    print(
        json.dumps(
            {
                "interrupted_tmp_preserved": True,
                "resume_completed": final_srt.is_file(),
                "resume_tmp_removed": not temporary.exists(),
                "second_run_state": state,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
