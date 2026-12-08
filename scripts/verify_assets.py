from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ASSETS = {
    "assets/ffmpeg.exe": {
        "size": 131_020_800,
        "sha256": "D222DEC42A031EA4EEC7886598D496677553BFFF5328612E069CC27D36AA668E",
        "source": "https://ffmpeg.org/ and BtbN FFmpeg-Builds",
    },
    "assets/sensevoice/model.int8.onnx": {
        "size": 239_233_841,
        "sha256": "C71F0CE00BEC95B07744E116345E33D8CBBE08CEF896382CF907BF4B51A2CD51",
        "source": "https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models",
    },
    "assets/sensevoice/tokens.txt": {
        "size": 315_894,
        "sha256": "F449EB28DC567533D7FA59BE34E2ABCA8784F771850C78A47FB731A31429A1DC",
        "source": "https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models",
    },
    "assets/vad/silero_vad.onnx": {
        "size": 643_854,
        "sha256": "9E2449E1087496D8D4CABA907F23E0BD3F78D91FA552479BB9C23AC09CBB1FD6",
        "source": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
    )
    args = parser.parse_args()
    root = args.root.resolve()

    report: dict[str, dict] = {}
    failed = False
    for relative, expected in ASSETS.items():
        path = root / relative
        entry = {
            **expected,
            "path": str(path),
            "exists": path.is_file(),
        }
        if path.is_file():
            entry["actual_size"] = path.stat().st_size
            entry["actual_sha256"] = sha256(path)
            entry["ok"] = (
                entry["actual_size"] == expected["size"]
                and entry["actual_sha256"] == expected["sha256"]
            )
        else:
            entry["ok"] = False
        failed = failed or not entry["ok"]
        report[relative] = entry

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
