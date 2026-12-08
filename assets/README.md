# Local Binary Assets

The binary assets are intentionally ignored by Git. Prepare them locally
before building the standalone EXE.

| Path | Size | SHA-256 |
| --- | ---: | --- |
| `assets/ffmpeg.exe` | 131020800 | `D222DEC42A031EA4EEC7886598D496677553BFFF5328612E069CC27D36AA668E` |
| `assets/sensevoice/model.int8.onnx` | 239233841 | `C71F0CE00BEC95B07744E116345E33D8CBBE08CEF896382CF907BF4B51A2CD51` |
| `assets/sensevoice/tokens.txt` | 315894 | `F449EB28DC567533D7FA59BE34E2ABCA8784F771850C78A47FB731A31429A1DC` |
| `assets/vad/silero_vad.onnx` | 643854 | `9E2449E1087496D8D4CABA907F23E0BD3F78D91FA552479BB9C23AC09CBB1FD6` |

Sources:

- SenseVoice model and tokens:
  <https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>
- Upstream SenseVoice:
  <https://huggingface.co/FunAudioLLM/SenseVoiceSmall>
- Silero VAD:
  <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx>
- FFmpeg:
  <https://ffmpeg.org/> and BtbN FFmpeg-Builds

Run `python scripts/verify_assets.py` after copying assets.
