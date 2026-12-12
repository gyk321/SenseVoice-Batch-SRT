# SenseVoice 批量字幕工具

[English](README.md) | **简体中文**

面向长视频与直播回放的 Windows 纯 CPU 离线批量语音转字幕工具。处理链路：

```text
音视频文件
  -> FFmpeg 输出 16 kHz / 单声道 / s16le PCM
  -> 内存流式读取
  -> Silero VAD 语音切分
  -> SenseVoice decode_streams 批量解码
  -> 文本清洗
  -> SRT 临时文件
  -> os.replace 原子提交
```

本工具不使用 CUDA、DirectML、Vulkan、Fun-ASR-Nano、GGUF 或 llama.cpp。

## 下载

请从 [GitHub Releases v1.0.0](https://github.com/gyk321/SenseVoice-Batch-SRT/releases/tag/v1.0.0)
下载：

- `SenseVoice-Batch-SRT.exe`
- `SenseVoice-Batch-SRT.exe.sha256`
- `config.example.json`

v1.0.0 EXE 的 SHA-256：

```text
E018C3A9568B09A0871E863C92B31088EA632308775E68C7D4FB8B1769DE541F
```

Windows 校验命令：

```powershell
Get-FileHash .\SenseVoice-Batch-SRT.exe -Algorithm SHA256
```

## 核心功能

- **纯 CPU 离线运行**：内置 SenseVoiceSmall INT8、Silero VAD 和 FFmpeg，不占用显存。
- **零临时 WAV**：FFmpeg 直接输出 PCM 到内存管道，按 0.5 秒分块读取。
- **轻量户外洗音**：默认使用 `aresample=async=1000,highpass=f=100,lowpass=f=7500`，
  `dynaudnorm` 可选开启。
- **Silero VAD**：过滤静音和底噪，保留语音段的绝对起止时间。
- **应用层硬切**：超过 15 秒的 VAD 段会在 11–15 秒低能量点二次切分。
- **批量解码**：单实例调用 `decode_streams()`，默认每批 8 段。
- **默认参数**：`workers=1`、`num_threads=4`、`batch_size=8`。
- **可选双进程**：两个独立 spawn 工作进程，每路 2 个推理线程和 1 个 FFmpeg 线程。
- **有效字幕跳过**：默认不重复处理已有合法 SRT，也不加载模型。
- **原子落盘**：只写 `.srt.tmp`，完成后执行 `flush + fsync + close + os.replace`。
- **错误隔离**：单个文件失败不会中断批次，错误记录到 EXE 同目录的 `batch_errors.log`。
- **手动错词挖掘**：GUI 可扫描当前或历史 SRT，生成分级候选报告、规则草稿和
  dry-run 对照，不会修改原始 SRT；正式规则只在审核后合入并自动备份。
- **纯净 SRT**：UTF-8 无 BOM、同名输出、序号连续，自动清除元信息标签和空字幕块。
- **可配置模型**：支持外部 SenseVoice INT8/FP32 `model.onnx`。

## 默认参数

- 工作进程：`1`
- 推理线程：`4`
- FFmpeg 线程：`2`
- batch size：`8`
- VAD 阈值：`0.58`
- 最小静音：`0.4` 秒
- 最大语音段：`20.0` 秒
- 应用层硬上限：`15.0` 秒
- 识别语言：`zh`
- `dynaudnorm`：关闭

双路模式会强制使用：

- 每个工作进程 2 个推理线程
- 每个工作进程 1 个 FFmpeg 线程
- workers 上限固定为 2

## 参考性能

测试环境：Intel Core i5-9300H，4 核 8 线程，16 GB RAM。  
测试样本：2 个约 45 分钟的 FLV，共 90 分钟。

| 模式 | 总墙钟 | 综合速度 | 峰值内存 |
| --- | ---: | ---: | ---: |
| **1 路 × 4 线程** | **529 秒** | **约 10.2×** | **约 1.14 GB** |
| 2 路 × 2 线程 | 589 秒 | 约 9.2× | 约 1.82 GB |

当前机器建议默认使用 1 路。

## 项目结构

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
    ffmpeg.exe                         [Git 忽略]
    sensevoice/model.int8.onnx          [Git 忽略]
    sensevoice/tokens.txt               [Git 忽略]
    vad/silero_vad.onnx                 [Git 忽略]
  config.example.json
  requirements.txt
```

模型、FFmpeg、EXE 和构建产物不会提交到 Git。克隆后请根据
`assets/README.md` 放置本地资产，并运行：

```powershell
python .\scripts\verify_assets.py
```

## 本地开发

要求：

- Windows 64 位
- Python 3.12
- `uv`

创建独立环境：

```powershell
.\scripts\uv.ps1 venv .venv --python 3.12 --managed-python
.\scripts\uv.ps1 pip install --python .\.venv\Scripts\python.exe -r .\requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

启动 GUI：

```powershell
.\.venv\Scripts\python.exe -m sensevoice_batch
```

无界面运行：

```powershell
.\.venv\Scripts\python.exe -m sensevoice_batch --headless `
  --workers 1 `
  --batch-size 8 `
  .\recordings\example.flv
```

输出为源文件同目录下的 `example.srt`。

## 配置

将 `config.example.json` 复制为 EXE 同目录的 `batch_config.json` 可覆盖默认值。
打包运行时内置模型从 PyInstaller 的临时资源目录读取，但该临时路径不会写入
用户配置文件或界面默认值。

常用配置：

```json
{
  "workers": 1,
  "batch_size": 8,
  "vad_threshold": 0.58,
  "vad_min_silence_duration": 0.4,
  "vad_max_speech_duration": 20.0,
  "hard_max_speech_duration": 15.0,
  "language": "zh",
  "dynaudnorm": false,
  "postprocess_rules_path": "",
  "candidate_target_words": [],
  "candidate_auto_merge": false,
  "llm_api_base": "",
  "llm_api_key": "",
  "llm_model": "",
  "llm_timeout": 45.0
}
```

`hard_max_speech_duration` 设为 `0` 或 `null` 可关闭应用层硬切。
`language` 支持 `zh`、`auto`、`en`、`ja`、`ko`、`yue`。
后处理规则示例见 `postprocess_rules.example.json`；未配置路径时不执行。
规则按数组顺序生效，`regex=false` 为普通字符串替换，
`regex=true` 使用正则替换：

```json
{
  "rules": [
    {"pattern": "皇叔", "replacement": "黄叔", "regex": false}
  ]
}
```

GUI 中的“挖掘本次候选”按钮会直接扫描当前批次 SRT；需要其他语料时，
使用“扫描历史目录”手动选择目录。产物输出到 EXE 同目录的
`tmp/rule-mining/<时间戳>/`，包括审核日志和 dry-run 对照。扫描结束会自动打开审核
窗口：Tier A 默认勾选，Tier B 不勾选；可合并选中规则、将未选中项写入
`ignored_candidates.json`，或撤销最近一次合入。没有配置
`postprocess_rules_path` 时严格只读，不会写入规则或忽略名单。

填写 OpenAI 兼容 Chat Completions 接口和模型后，Tier B 会先经过每批 15–25 条的
LLM 微批量裁判，再由本地代码禁止单字替换、宽泛通配符和非法后顾断言，校验正则并
统计历史命中数；通过项自动合入，驳回项自动写入忽略名单。默认超时为 45 秒，可在
GUI 调整。接口配置留空时完全离线运行，API Key 只用于请求头，不写入示例配置或审计
报告。合入前会在同目录创建
`postprocess_rules.json.bak.<时间戳>`，可从结果窗口一键回滚。

## 构建独立 EXE

```powershell
.\scripts\build_exe.ps1
```

输出：

```text
dist/SenseVoice-Batch-SRT.exe
```

spec 只使用本仓库相对路径。FFmpeg 固定读取 `assets/ffmpeg.exe`，不会依赖构建机 PATH。

## 无界面验收

```powershell
.\dist\SenseVoice-Batch-SRT.exe --headless `
  --workers 1 `
  --force `
  --metrics-json .\smoke-metrics.json `
  .\sample.mp3
```

退出码 `0` 表示所有文件已完成或被跳过。

## 压测

```powershell
uv run --with psutil python .\scripts\benchmark_exclusive_batch.py `
  --test-dir .\recordings `
  --output .\benchmark-output
```

脚本会输出：

- 1 路与 2 路总耗时
- 进程树峰值内存
- 单文件 ASR 耗时与 RTF
- 开头字幕和 43–45 分钟字幕抽样

## 中断与 SRT 校验

```powershell
uv run --with psutil python .\scripts\verify_interrupt_resume.py `
  --exe .\dist\SenseVoice-Batch-SRT.exe `
  --source .\sample.mp3

python .\scripts\validate_srt_outputs.py .\sample.srt
```

## 运行文件

- 最终字幕：`<输入目录>/<输入文件名>.srt`
- 临时字幕：`<输入目录>/<输入文件名>.srt.tmp`
- 默认错误日志：`EXE 同目录/batch_errors.log`

识别期间只打开 `.srt.tmp`。全部完成后才通过 `os.replace()` 提交最终 SRT。

## 许可证

项目源码采用 MIT License。SenseVoice、sherpa-onnx、Silero VAD、FFmpeg 及其他
第三方组件的许可与分发注意事项见 `THIRD_PARTY_NOTICES.md`。
