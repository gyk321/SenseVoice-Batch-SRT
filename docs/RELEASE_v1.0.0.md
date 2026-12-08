## 简介

面向长视频与直播回放场景打造的 **Windows 纯 CPU 离线批量语音转字幕工具**。基于 `sherpa-onnx` + `SenseVoiceSmall` + `Silero VAD` + `FFmpeg` 打包为单个可执行文件，无需独立显卡，无需配置 Python 或 CUDA 环境，双击即可批量生成干净、精准对齐的同名 `.srt` 字幕，可直接衔接 AutoClip 等下游剪辑工作流。

---

## 核心功能亮点

- **开箱即用，纯 CPU 离线运行**：单文件内嵌 SenseVoiceSmall（INT8）、Silero VAD 与 FFmpeg，零外部运行环境依赖，不占用显存。
- **FFmpeg 内存管道直通**：流式读取 FLV/MP4 等音视频并转为 16 kHz PCM 直送内存，全程不生成临时 WAV。
- **户外抗噪与防时间轴漂移**：使用 `aresample=async=1000`、高低通滤波和动态音量均衡，减轻风噪并降低长录播丢包造成的时间偏移。
- **Silero VAD + 批量解码**：自动切分有效语音、过滤静音，通过单实例 `decode_streams()` 批量识别，默认每批 8 段。
- **断点续传与原子落盘**：只写 `.srt.tmp`，完成后执行 `flush + fsync + close + os.replace`；异常中断后可自动清理残片并重新处理。
- **有效字幕自动跳过**：已有合法 SRT 默认标记为“已跳过”，不会加载模型；可通过强制重跑重新生成。
- **单文件错误隔离**：损坏视频不会中断整个批次，错误栈与 FFmpeg stderr 会记录到 EXE 同目录的 `batch_errors.log`。
- **纯净同名 SRT**：严格输出到源视频目录并保持同名，UTF-8 无 BOM，开启 ITN，自动清除 `<|...|>` 元信息标签和空字幕块。

---

## 性能实测与硬件建议

### 推荐配置

- **操作系统**：Windows 10 / 11（64 位）
- **处理器**：4 核及以上 x64 CPU，无需独立显卡
- **内存**：建议 8 GB 及以上

### 实测参考

测试环境：Intel Core i5-9300H（4 核 8 线程）/ 16 GB RAM。  
测试样本：2 个 45 分钟直播回放 FLV，总计 90 分钟，单文件约 700 MB。

| 运行模式 | 90 分钟总耗时 | 综合处理速度 | 进程树峰值内存 | 建议 |
| :--- | :---: | :---: | :---: | :--- |
| **1 路 × 4 线程（默认推荐）** | **529 秒（约 8.8 分钟）** | **约 10.2×** | **约 1.14 GB** | 4 核 CPU 最优选择，速度更快且省内存 |
| 2 路 × 2 线程（可选） | 589 秒（约 9.8 分钟） | 约 9.2× | 约 1.82 GB | 仅建议 6 核及以上 CPU 自行测试 |

---

## 快速上手

1. **下载运行**：从下方 Assets 下载 `SenseVoice-Batch-SRT.exe`，放到任意可写目录后双击。单文件首次启动需要解压，通常等待数秒。
2. **导入视频**：点击“添加文件”或“添加文件夹”，支持 `.flv`、`.mp4`、`.mkv`、`.wav` 等常见格式。
3. **确认参数（默认即推荐值）**：
   - 工作进程：`1 路`
   - 批大小：`8`
   - VAD 阈值：`0.58`
   - 最大语音段：`20.0 秒`
   - 识别语言：`中文`
4. **开始转写**：点击“开始批量转写”。完成后，每个源文件同目录下会生成同名 `.srt`。
5. **异常排查与模型替换**：
   - 查看 EXE 同目录的 `batch_errors.log`，修复后可点击“重试失败项”。
   - 可手动选择外部 SenseVoice FP32 `model.onnx`，无需修改代码。

---

## 文件校验

| 文件 | 大小 | SHA-256 |
| :--- | :--- | :--- |
| `SenseVoice-Batch-SRT.exe` | 250,422,685 字节（约 239 MB） | `E018C3A9568B09A0871E863C92B31088EA632308775E68C7D4FB8B1769DE541F` |

Windows PowerShell 校验命令：

```powershell
Get-FileHash .\SenseVoice-Batch-SRT.exe -Algorithm SHA256
```

Release Assets 同时提供：

- `SenseVoice-Batch-SRT.exe`
- `SenseVoice-Batch-SRT.exe.sha256`
- `config.example.json`

---

## 源码与资产说明

GitHub 仓库仅提交源码、构建脚本、配置示例和文档。SenseVoice 模型、FFmpeg、Silero VAD、EXE 和构建产物不会进入 Git 历史。

克隆仓库后，请按照 `assets/README.md` 准备本地资产，并执行：

```powershell
python .\scripts\verify_assets.py
.\scripts\build_exe.ps1
```

---

## 致谢

本项目基于并感谢以下开源项目：

- [SenseVoice](https://github.com/FunAudioLLM/SenseVoice)
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [FFmpeg](https://ffmpeg.org/)

第三方许可证与分发注意事项见仓库中的 `THIRD_PARTY_NOTICES.md`。
