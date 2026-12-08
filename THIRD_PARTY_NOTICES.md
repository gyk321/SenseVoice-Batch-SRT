# Third-Party Notices

This repository contains original orchestration code and does not commit model
weights, FFmpeg binaries, or generated executables to Git. Locally bundled
assets and build outputs remain subject to the upstream licenses below.

## SenseVoice / SenseVoiceSmall

- Project: <https://github.com/FunAudioLLM/SenseVoice>
- Model: <https://huggingface.co/FunAudioLLM/SenseVoiceSmall>
- License and model-use terms: follow the upstream repository and model card.

## sherpa-onnx

- Project: <https://github.com/k2-fsa/sherpa-onnx>
- License: Apache License 2.0.

## Silero VAD

- Project: <https://github.com/snakers4/silero-vad>
- Distributed ONNX model source:
  <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx>
- License: follow the upstream Silero VAD repository and model distribution terms.

## FFmpeg

- Project: <https://ffmpeg.org/>
- Common Windows builds: <https://github.com/BtbN/FFmpeg-Builds>
- The local verified build reports version `n7.1-14-g87ccf995cb-20241020`
  and is configured with `--enable-gpl --enable-version3`.
- Because the local EXE embeds this GPL-enabled FFmpeg binary, redistribution
  of that EXE must satisfy FFmpeg's GPL and source-availability requirements.
- The FFmpeg binary and the built EXE are excluded from Git.

## wxPython

- Project: <https://wxpython.org/>
- License: wxWindows Library Licence.

## NumPy

- Project: <https://numpy.org/>
- License: BSD-3-Clause.

## Reference project

The original FunASR GGUF prototype and architecture reference:

- Upstream author: <https://github.com/HaujetZhao>

This extracted repository retains only the pure CPU SenseVoice batch SRT
orchestration needed by the v7 product and excludes Fun-ASR-Nano, DirectML,
Vulkan, GGUF decoder, and llama.cpp components.
