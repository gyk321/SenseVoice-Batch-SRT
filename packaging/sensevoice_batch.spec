import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs


APP_NAME = os.environ.get("SENSEVOICE_BATCH_NAME", "SenseVoice-Batch-SRT")
PROJECT_ROOT = Path(SPECPATH).resolve().parent

ffmpeg = PROJECT_ROOT / "assets" / "ffmpeg.exe"
if not ffmpeg.is_file():
    raise FileNotFoundError(
        f"Build requires bundled FFmpeg: {ffmpeg}"
    )

datas = [
    (ffmpeg, "assets"),
    (
        str(PROJECT_ROOT / "assets" / "sensevoice" / "model.int8.onnx"),
        "assets/sensevoice",
    ),
    (
        str(PROJECT_ROOT / "assets" / "sensevoice" / "tokens.txt"),
        "assets/sensevoice",
    ),
    (
        str(PROJECT_ROOT / "assets" / "vad" / "silero_vad.onnx"),
        "assets/vad",
    ),
]
datas += collect_data_files("sherpa_onnx")
datas += collect_data_files("pypinyin")
binaries = collect_dynamic_libs("sherpa_onnx")

a = Analysis(
    [str(PROJECT_ROOT / "src" / "run_sensevoice_batch.py")],
    pathex=[
        str(PROJECT_ROOT / "src"),
    ],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "sensevoice_batch",
        "sensevoice_batch.app",
        "sensevoice_batch.batch_config",
        "sensevoice_batch.batch_processor",
        "sensevoice_batch.candidate_mining",
        "sensevoice_batch.exclusive_worker",
        "sensevoice_batch.llm_rule_judge",
        "sensevoice_batch.postprocess",
        "sensevoice_batch.resources",
        "sensevoice_batch.sensevoice_backend",
        "sensevoice_batch.srt_output",
        "sensevoice_batch.streaming_media",
        "sensevoice_batch.vad_segmenter",
        "sensevoice_batch.worker_pipeline",
        "multiprocessing",
        "multiprocessing.spawn",
        "numpy",
        "pypinyin",
        "sherpa_onnx",
        "wx",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "matplotlib",
        "modelscope",
        "onnx",
        "onnxruntime",
        "onnxruntime-directml",
        "onnxscript",
        "scipy",
        "sentencepiece",
        "torch",
        "torchaudio",
        "transformers",
        "watchdog",
    ],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
