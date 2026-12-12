# SenseVoice Batch SRT

**English** | [简体中文](README.zh-CN.md)

A Windows batch transcriber that converts long livestream recordings into
same-name SRT files using a pure CPU pipeline:

```text
video/audio
  -> FFmpeg PCM stdout (16 kHz mono s16le)
  -> streaming memory reader
  -> Silero VAD segmentation
  -> SenseVoice decode_streams batch decoding
  -> cleaned SRT
  -> atomic .srt.tmp -> .srt replacement
```

The application does not use CUDA, DirectML, Vulkan, Fun-ASR-Nano, GGUF, or
llama.cpp.

## Download

Download the standalone Windows executable from
[GitHub Releases v1.0.0](https://github.com/gyk321/SenseVoice-Batch-SRT/releases/tag/v1.0.0):

- `SenseVoice-Batch-SRT.exe`
- `SenseVoice-Batch-SRT.exe.sha256`
- `config.example.json`

The v1.0.0 executable SHA-256 is:

```text
E018C3A9568B09A0871E863C92B31088EA632308775E68C7D4FB8B1769DE541F
```

## Features

- FFmpeg memory pipe with no intermediate WAV files.
- Base outdoor filter chain:
  `aresample=async=1000,highpass=f=100,lowpass=f=7500`.
  Dynamic normalization is disabled by default but remains configurable.
- Background FFmpeg stderr drain and child-process cleanup.
- Silero VAD segmented by speech with absolute timestamps.
- VAD output over 15 seconds is split at a low-energy point between 11 and
  15 seconds.
- One recognizer per worker and batched `decode_streams()` calls.
- Default `workers=1`, `num_threads=4`, `batch_size=8`.
- Optional two independent spawn workers, each using two inference threads
  and one FFmpeg thread.
- Valid existing SRT files are skipped unless force mode is enabled.
- Atomic SRT writes with stale temporary-file cleanup.
- Per-file failure isolation and `batch_errors.log`.
- Manual candidate mining through separate current-batch and history-directory
  GUI buttons. It writes review artifacts only and never changes source SRT
  files or the active rule file.
- RTF, elapsed time, cue count, and batch summary logging.
- Configurable model path, token path, VAD model, threshold, and segment limit.
- Configurable `dynaudnorm`, language mode, hard speech limit, and ordered
  post-processing replacement rules.

## Project Layout

```text
SenseVoice-Batch-SRT/
  src/
    run_sensevoice_batch.py
    sensevoice_batch/
  packaging/
    sensevoice_batch.spec
  scripts/
    build_exe.ps1
    uv.ps1
    verify_assets.py
    benchmark_exclusive_batch.py
    verify_interrupt_resume.py
    validate_srt_outputs.py
  assets/
    ffmpeg.exe                         (ignored)
    sensevoice/model.int8.onnx          (ignored)
    sensevoice/tokens.txt               (ignored)
    vad/silero_vad.onnx                 (ignored)
  config.example.json
  requirements.txt
```

## Prepare Assets

Copy the required binaries into `assets/` using the paths documented in
`assets/README.md`, then verify them:

```powershell
python .\scripts\verify_assets.py
```

All binary assets are ignored by Git. Do not add ONNX models, FFmpeg, or built
EXE files to Git history.

## Development

Requirements:

- Windows 64-bit
- Python 3.12
- `uv`

Create an isolated environment:

```powershell
.\scripts\uv.ps1 venv .venv --python 3.12 --managed-python
.\scripts\uv.ps1 pip install --python .\.venv\Scripts\python.exe -r .\requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

Launch the GUI:

```powershell
.\.venv\Scripts\python.exe -m sensevoice_batch
```

Headless usage:

```powershell
.\.venv\Scripts\python.exe -m sensevoice_batch --headless `
  --workers 1 `
  --batch-size 8 `
  .\recordings\example.flv
```

The SRT is written next to the input file as `example.srt`.

## Configuration

Copy `config.example.json` to `batch_config.json` next to the EXE for local
overrides. The packaged EXE resolves built-in models inside its temporary
runtime bundle and never persists that temporary path into user configuration.

Important defaults:

```json
{
  "workers": 1,
  "batch_size": 8,
  "vad_threshold": 0.58,
  "vad_min_silence_duration": 0.4,
  "vad_max_speech_duration": 20.0
}
```

Inference thread counts are derived from worker count:

- One worker: 4 inference threads, 2 FFmpeg threads.
- Two workers: 2 inference threads per worker, 1 FFmpeg thread per worker.

The worker limit is enforced at two.

## Build Standalone EXE

```powershell
.\scripts\build_exe.ps1
```

Output:

```text
dist/SenseVoice-Batch-SRT.exe
```

The spec uses only paths relative to the new repository. FFmpeg is read from
`assets/ffmpeg.exe`; it is no longer discovered from the build machine PATH.

## Headless Verification

```powershell
.\dist\SenseVoice-Batch-SRT.exe --headless `
  --workers 1 `
  --force `
  --metrics-json .\smoke-metrics.json `
  .\sample.mp3
```

Exit code `0` means all files were transcribed or skipped. A missing input,
bad model, decode error, or incomplete transcription returns a non-zero code.

## Benchmark

The benchmark script requires `psutil` and two or more user-provided FLV files:

```powershell
uv run --with psutil python .\scripts\benchmark_exclusive_batch.py `
  --test-dir .\recordings `
  --output .\benchmark-output
```

It reports:

- One-worker and two-worker wall time.
- Process-tree peak RSS.
- Per-file ASR time and RTF.
- First subtitles and subtitles near the 43rd through 45th minute.

## Interrupt and SRT Validation

```powershell
uv run --with psutil python .\scripts\verify_interrupt_resume.py `
  --exe .\dist\SenseVoice-Batch-SRT.exe `
  --source .\sample.mp3

python .\scripts\validate_srt_outputs.py .\sample.srt
```

## Runtime Files

- Final subtitles: `<input-directory>/<input-stem>.srt`
- Error log: next to the EXE as `batch_errors.log` by default
- Temporary SRT: `<input-directory>/<input-stem>.srt.tmp`

Only the temporary SRT is opened during recognition. The final SRT is committed
with `os.replace()` after all cues are complete.
