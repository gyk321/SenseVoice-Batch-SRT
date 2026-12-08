from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import psutil


TIMELINE = re.compile(
    r"^(?P<sh>\d{2}):(?P<sm>\d{2}):(?P<ss>\d{2}),(?P<sms>\d{3})"
    r" --> "
    r"(?P<eh>\d{2}):(?P<em>\d{2}):(?P<es>\d{2}),(?P<ems>\d{3})$"
)


def parse_srt(path: Path) -> list[dict]:
    cues: list[dict] = []
    text = path.read_text(encoding="utf-8-sig").strip()
    for block in re.split(r"\r?\n\s*\r?\n", text):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            continue
        match = TIMELINE.fullmatch(lines[1].strip())
        if match is None:
            continue
        values = {key: int(value) for key, value in match.groupdict().items()}
        start = (
            values["sh"] * 3600
            + values["sm"] * 60
            + values["ss"]
            + values["sms"] / 1000
        )
        end = (
            values["eh"] * 3600
            + values["em"] * 60
            + values["es"]
            + values["ems"] / 1000
        )
        cues.append(
            {
                "index": int(lines[0].strip()),
                "start": start,
                "end": end,
                "time": lines[1].strip(),
                "text": "\n".join(lines[2:]).strip(),
            }
        )
    return cues


def snippets_for(path: Path) -> dict:
    cues = parse_srt(path)
    tail_start = 43 * 60
    return {
        "first": cues[:5],
        "tail_43_to_45": [
            cue for cue in cues if cue["end"] >= tail_start
        ][-8:],
        "cue_count": len(cues),
        "last_timestamp": cues[-1]["time"] if cues else None,
    }


def process_tree_rss(process: psutil.Process) -> int:
    total = 0
    try:
        processes = [process, *process.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0
    for item in processes:
        try:
            total += item.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def run_mode(
    executable: Path,
    files: list[Path],
    workers: int,
    artifacts: Path,
) -> dict:
    metrics_path = artifacts / f"metrics-{workers}w.json"
    command = [
        str(executable),
        "--headless",
        "--force",
        "--workers",
        str(workers),
        "--batch-size",
        "8",
        "--metrics-json",
        str(metrics_path),
        *map(str, files),
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=str(executable.parent),
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    psutil_process = psutil.Process(process.pid)
    peak_rss = 0
    while process.poll() is None:
        peak_rss = max(peak_rss, process_tree_rss(psutil_process))
        time.sleep(0.25)
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(
            f"{workers} 路压测失败，退出码 {process.returncode}"
        )
    if not metrics_path.is_file():
        raise RuntimeError(f"缺少压测指标文件: {metrics_path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for result in metrics["results"].values():
        srt = result.get("srt")
        result["snippets"] = snippets_for(Path(srt)) if srt else None
    metrics["wall_elapsed_seconds"] = elapsed
    metrics["peak_process_tree_rss_mb"] = peak_rss / (1024 * 1024)
    metrics["command"] = command
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exe",
        type=Path,
        default=Path("dist/SenseVoice-Batch-SRT.exe"),
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark-output"),
    )
    args = parser.parse_args()

    executable = args.exe.resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    files = sorted(args.test_dir.resolve().glob("*.flv"))[:2]
    if len(files) < 2:
        raise RuntimeError("压测目录中至少需要两个 FLV。")

    artifacts = args.output.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    summary = {
        "files": [
            {"path": str(path), "size": path.stat().st_size}
            for path in files
        ],
        "modes": {},
    }
    for workers in (1, 2):
        print(f"开始 {workers} 路压测...", flush=True)
        summary["modes"][f"workers_{workers}"] = run_mode(
            executable,
            files,
            workers,
            artifacts,
        )

    summary_path = artifacts / "benchmark_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"压测汇总: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
