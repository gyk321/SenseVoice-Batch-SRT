# 使用说明

## 图形界面

双击 `SenseVoice-Batch-SRT.exe`，添加视频或文件夹后开始处理。

每个输入文件会在同一目录生成同名 SRT：

```text
直播回放.flv -> 直播回放.srt
```

转录完成后可点击“挖掘本次候选”，直接扫描当前批次生成的 SRT。
需要其他语料时，点击“扫描历史目录”手动选择目录。两个入口都会复用
当前“后处理规则”路径；留空则不做规则预应用，也不会写入正式规则或忽略名单。
工具会生成候选报告、分级审核数据、规则草稿和 dry-run 对照，不会修改原始 SRT。
扫描完成后会弹出审核窗口：Tier A 默认勾选，Tier B 默认不勾选，可一键合并、
忽略或撤销最近一次合入。

Tier B 可以选择性启用 OpenAI 兼容 Chat Completions 裁判：在界面的
`LLM 自动裁判` 中填写 Base、模型和可选的 Key。启用后模型返回项仍要通过本地
单字禁用、正则编译和历史 SRT 命中校验，安全通过后才自动合入；驳回项写入
同目录的 `ignored_candidates.json`。所有自动操作都会留下
`tmp/rule-mining/<时间戳>/` 审计产物，并先备份正式规则。
请求默认按每批 20 条发送，超时默认 45 秒，可在 GUI 的“超时”设置中调整；
接口支持严格 `json_schema` 时会优先使用，遇到 HTTP 400 自动降级到
`json_object` 重试一次。

产物位于 EXE 同目录的 `tmp/rule-mining/<时间戳>/`：

```text
candidates_report.md
draft_rules.json
dry_run_diff.md
```

默认参数：

- 工作进程：1
- 推理线程：4
- FFmpeg 线程：2
- batch size：8
- VAD 阈值：0.58
- 最小静音：0.4 秒
- 最大语音段：20 秒
- 应用层硬上限：15 秒（11–15 秒低能量点智能切分）
- 默认语言：`zh`
- 默认关闭 `dynaudnorm`

同时运行两个工作进程时，每个进程使用 2 个推理线程和 1 个 FFmpeg 线程。
当前 4 核 8 线程机器建议默认使用 1 路。

## 跳过规则

- 已有合法 SRT：默认跳过，不加载模型。
- 空文件或损坏 SRT：重新处理。
- 勾选强制重跑：忽略已有 SRT，重新处理。

## 原子写入

识别过程中只写 `.srt.tmp`。完成后执行：

```text
flush -> fsync -> close -> os.replace(.srt.tmp, .srt)
```

强杀或断电后，下次运行会删除残留 `.srt.tmp` 并重新处理。

## 错误日志

单个文件失败不会中止整个队列。错误栈和 FFmpeg stderr 末尾内容写入：

```text
EXE 同目录/batch_errors.log
```

界面中可以修改日志位置。

## 命令行

```powershell
.\SenseVoice-Batch-SRT.exe --headless --workers 1 --batch-size 8 `
  --force --metrics-json .\metrics.json .\video.flv
```

常用参数：

```text
--workers 1|2
--batch-size 4..16
--model-path <model.onnx>
--tokens-path <tokens.txt>
--vad-model <silero_vad.onnx>
--vad-threshold 0.58
--vad-max-speech 20
--hard-max-speech 15
--language zh
--dynaudnorm
--no-dynaudnorm
--postprocess-rules <rules.json>
--error-log <path>
--metrics-json <path>
--force
```

配置覆盖可以写入 EXE 同目录的 `batch_config.json`，字段见
`config.example.json`。

`hard_max_speech_duration` 设置为 `0` 或 `null` 时关闭硬上限。
后处理规则文件默认不加载；格式见 `postprocess_rules.example.json`。

候选挖掘相关配置还包括：

```json
{
  "candidate_target_words": [],
  "candidate_auto_merge": false,
  "llm_api_base": "",
  "llm_api_key": "",
  "llm_model": "",
  "llm_timeout": 45.0
}
```

`llm_api_base` 可填写 OpenAI 兼容服务的 `/v1` 根路径；工具会请求
`/chat/completions`。API Key 仅作为请求头发送，不写入审计产物；三项 LLM
地址/Key/模型配置留空时完全离线运行。
