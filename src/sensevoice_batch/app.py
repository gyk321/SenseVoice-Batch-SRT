from __future__ import annotations

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("ORT_NUM_THREADS", "4")

import wx

from .batch_config import (
    BatchConfig,
    application_dir,
    load_batch_config,
)
from .batch_processor import (
    SUPPORTED_EXTENSIONS,
    BatchItemResult,
    ExclusiveBatchProcessor,
)
from .resources import find_ffmpeg, probe_media_duration, resource_root
from .candidate_mining import mine_srt_files, mine_srt_history
from .llm_rule_judge import judge_candidates
from .postprocess import (
    add_ignored_candidates,
    merge_postprocess_rules,
    rollback_last_merge,
)


APP_TITLE = "SenseVoice 纯 CPU 批量字幕工具"
BUNDLED_MODEL_LABEL = "内置 SenseVoiceSmall (model.int8.onnx)"
LANGUAGE_OPTIONS = (
    ("中文", "zh"),
    ("自动识别", "auto"),
    ("英文", "en"),
    ("日文", "ja"),
    ("韩语", "ko"),
    ("粤语", "yue"),
)
WILDCARD = (
    "音视频文件|"
    + ";".join(f"*{suffix}" for suffix in sorted(SUPPORTED_EXTENSIONS))
    + "|所有文件|*.*"
)


@dataclass
class QueueRow:
    source: Path
    status: str = "等待中"
    status_text: str = "等待中"
    duration: str = "读取中..."


class CandidateReviewDialog(wx.Dialog):
    def __init__(
        self,
        parent: wx.Window,
        candidates: list[dict],
        rules_path: Path | None,
    ) -> None:
        super().__init__(
            parent,
            title="审核错词候选",
            size=(1050, 650),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self.candidates = candidates
        self.rules_path = rules_path
        self.action: str | None = None
        self.selected_ids: set[str] = set()
        self.unselected_ids: set[str] = set()

        panel = wx.Panel(self)
        root = wx.BoxSizer(wx.VERTICAL)
        panel.SetSizer(root)
        info = (
            "勾选要合入的规则。Tier A 默认勾选，Tier B 默认不勾选。"
            if rules_path is not None
            else "未配置正式规则文件：本次仅只读审核，不能合并或写入忽略名单。"
        )
        root.Add(
            wx.StaticText(panel, label=info),
            0,
            wx.EXPAND | wx.ALL,
            12,
        )
        self.list_box = wx.CheckListBox(panel)
        for candidate in candidates:
            rule = candidate.get("rule")
            example = ""
            if rule:
                example = (
                    f"{candidate.get('before', '')} => "
                    f"{candidate.get('after', '')}"
                )
            self.list_box.Append(
                (
                    f"{candidate.get('candidate', candidate.get('wrong', ''))} -> "
                    f"{candidate.get('suggested_target', candidate.get('suggested', ''))} | "
                    f"Tier {candidate['tier']} | "
                    f"词典 {'是' if candidate.get('in_dictionary') else '否'} | "
                    f"命中 {candidate.get('matches', 0)} | "
                    f"{example or '仅报告，无可执行规则'}"
                )
            )
        for index, candidate in enumerate(candidates):
            self.list_box.Check(
                index,
                bool(
                    rules_path is not None
                    and candidate.get("approved")
                    and candidate.get("rule")
                ),
            )
        root.Add(self.list_box, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)

        buttons = wx.BoxSizer(wx.HORIZONTAL)
        self.merge_button = wx.Button(panel, label="合并选中规则")
        self.ignore_button = wx.Button(
            panel,
            label="将未选中项加入忽略名单",
        )
        self.rollback_button = wx.Button(panel, label="撤销上次合入")
        close_button = wx.Button(panel, wx.ID_CANCEL, "关闭")
        for button in (
            self.merge_button,
            self.ignore_button,
            self.rollback_button,
        ):
            buttons.Add(button, 0, wx.RIGHT, 8)
        buttons.AddStretchSpacer()
        buttons.Add(close_button)
        root.Add(buttons, 0, wx.EXPAND | wx.ALL, 12)
        if rules_path is None:
            self.merge_button.Disable()
            self.ignore_button.Disable()
            self.rollback_button.Disable()

        self.merge_button.Bind(wx.EVT_BUTTON, self._on_merge)
        self.ignore_button.Bind(wx.EVT_BUTTON, self._on_ignore)
        self.rollback_button.Bind(
            wx.EVT_BUTTON,
            self._on_rollback,
        )
        self.CentreOnParent()

    def _collect(self) -> None:
        self.selected_ids = {
            self.candidates[index]["id"]
            for index in range(len(self.candidates))
            if self.list_box.IsChecked(index)
        }
        self.unselected_ids = {
            self.candidates[index]["id"]
            for index in range(len(self.candidates))
            if not self.list_box.IsChecked(index)
        }

    def _on_merge(self, _event) -> None:
        self._collect()
        self.action = "merge"
        self.EndModal(wx.ID_OK)

    def _on_ignore(self, _event) -> None:
        self._collect()
        self.action = "ignore"
        self.EndModal(wx.ID_OK)

    def _on_rollback(self, _event) -> None:
        self.action = "rollback"
        self.EndModal(wx.ID_OK)


class MergeSummaryDialog(wx.Dialog):
    """Small result dialog with a one-click rollback action."""

    def __init__(
        self,
        parent: wx.Window,
        summary: str,
        can_rollback: bool,
    ) -> None:
        super().__init__(
            parent,
            title="候选规则合入结果",
            style=wx.DEFAULT_DIALOG_STYLE,
        )
        self.rollback_requested = False
        panel = wx.Panel(self)
        root = wx.BoxSizer(wx.VERTICAL)
        root.Add(
            wx.StaticText(panel, label=summary),
            1,
            wx.EXPAND | wx.ALL,
            16,
        )
        buttons = wx.BoxSizer(wx.HORIZONTAL)
        if can_rollback:
            rollback = wx.Button(panel, label="撤销上次合入")
            rollback.Bind(wx.EVT_BUTTON, self._on_rollback)
            buttons.Add(rollback, 0, wx.RIGHT, 8)
        close = wx.Button(panel, wx.ID_OK, "关闭")
        close.Bind(wx.EVT_BUTTON, self._on_close)
        buttons.AddStretchSpacer()
        buttons.Add(close)
        root.Add(buttons, 0, wx.EXPAND | wx.ALL, 12)
        panel.SetSizerAndFit(root)
        self.Fit()
        self.CentreOnParent()

    def _on_rollback(self, _event) -> None:
        self.rollback_requested = True
        self.EndModal(wx.ID_OK)

    def _on_close(self, _event) -> None:
        self.EndModal(wx.ID_OK)


class BatchFrame(wx.Frame):
    def __init__(self) -> None:
        super().__init__(
            None,
            title=APP_TITLE,
            size=(1180, 820),
            style=wx.DEFAULT_FRAME_STYLE,
        )
        self.SetMinSize((980, 700))

        self.root_dir = resource_root()
        self.config = load_batch_config(self.root_dir)
        bundled_model_path = (
            self.root_dir / "assets" / "sensevoice" / "model.int8.onnx"
        ).resolve()
        self._uses_bundled_model_default = (
            self.config.model_path.resolve() == bundled_model_path
        )
        self.events: queue.Queue = queue.Queue()
        self.duration_requests: queue.Queue = queue.Queue()
        self.rows: list[QueueRow] = []
        self.row_index: dict[int, int] = {}
        self.results: dict[int, BatchItemResult] = {}
        self.running = False
        self.mining = False
        self.running_total = 0
        self.processor: ExclusiveBatchProcessor | None = None
        self.cancel_event = threading.Event()
        self.terminal_row_ids: set[int] = set()
        self.worker_thread: threading.Thread | None = None
        self.batch_started_at: float | None = None

        self._build_ui()
        self.timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._pump_events, self.timer)
        self.timer.Start(100)
        self.Bind(wx.EVT_CLOSE, self._on_close)

        self.duration_worker = threading.Thread(
            target=self._duration_worker,
            name="media-duration-worker",
            daemon=True,
        )
        self.duration_worker.start()
        self._append_log(
            "就绪：纯 SenseVoice CPU，流式内存管道，SRT 原子写入。"
        )
        self.Centre()

    def _font(self, size: int, bold: bool = False) -> wx.Font:
        weight = wx.FONTWEIGHT_BOLD if bold else wx.FONTWEIGHT_NORMAL
        return wx.Font(
            size,
            wx.FONTFAMILY_DEFAULT,
            wx.FONTSTYLE_NORMAL,
            weight,
            faceName="Microsoft YaHei UI",
        )

    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        panel.SetBackgroundColour(wx.Colour("#f3f5f7"))
        main = wx.BoxSizer(wx.VERTICAL)
        panel.SetSizer(main)

        title = wx.StaticText(panel, label=APP_TITLE)
        title.SetFont(self._font(19, True))
        title.SetForegroundColour(wx.Colour("#17212b"))
        main.Add(title, 0, wx.LEFT | wx.RIGHT | wx.TOP, 18)

        subtitle = wx.StaticText(
            panel,
            label="FFmpeg PCM 管道 → Silero VAD → SenseVoice 批量解码 → 同名 SRT",
        )
        subtitle.SetFont(self._font(10))
        subtitle.SetForegroundColour(wx.Colour("#607080"))
        main.Add(subtitle, 0, wx.LEFT | wx.RIGHT | wx.TOP, 18)

        file_box = wx.StaticBoxSizer(wx.VERTICAL, panel, "文件队列")
        file_panel = file_box.GetStaticBox()
        file_panel.SetBackgroundColour(wx.Colour("#ffffff"))
        file_panel.SetFont(self._font(10, True))

        toolbar = wx.BoxSizer(wx.HORIZONTAL)
        self.add_files_button = wx.Button(file_panel, label="添加文件")
        self.add_folder_button = wx.Button(file_panel, label="添加文件夹")
        self.remove_button = wx.Button(file_panel, label="移除选中")
        self.clear_button = wx.Button(file_panel, label="清空")
        self.retry_button = wx.Button(file_panel, label="重试失败项")
        self.up_button = wx.Button(file_panel, label="上移")
        self.down_button = wx.Button(file_panel, label="下移")
        for button in (
            self.add_files_button,
            self.add_folder_button,
            self.remove_button,
            self.clear_button,
            self.retry_button,
        ):
            button.SetFont(self._font(9))
            toolbar.Add(button, 0, wx.RIGHT, 8)
        toolbar.AddStretchSpacer()
        for button in (self.up_button, self.down_button):
            button.SetFont(self._font(9))
            toolbar.Add(button, 0, wx.LEFT, 8)
        file_box.Add(toolbar, 0, wx.EXPAND | wx.ALL, 10)

        self.list_ctrl = wx.ListCtrl(
            file_panel,
            style=wx.LC_REPORT | wx.LC_HRULES | wx.LC_VRULES | wx.BORDER_SIMPLE,
        )
        self.list_ctrl.SetFont(self._font(9))
        self.list_ctrl.InsertColumn(0, "序号", width=58)
        self.list_ctrl.InsertColumn(1, "文件名", width=280)
        self.list_ctrl.InsertColumn(2, "时长", width=95)
        self.list_ctrl.InsertColumn(3, "所在目录", width=375)
        self.list_ctrl.InsertColumn(4, "状态", width=230)
        self.list_ctrl.Bind(wx.EVT_LIST_ITEM_ACTIVATED, self._open_row_result)
        file_box.Add(
            self.list_ctrl,
            1,
            wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM,
            10,
        )
        main.Add(file_box, 1, wx.EXPAND | wx.ALL, 14)

        settings_box = wx.StaticBoxSizer(wx.VERTICAL, panel, "处理设置")
        settings_panel = settings_box.GetStaticBox()
        settings_panel.SetBackgroundColour(wx.Colour("#ffffff"))
        settings_panel.SetFont(self._font(10, True))

        model_row = wx.BoxSizer(wx.HORIZONTAL)
        model_label = wx.StaticText(settings_panel, label="SenseVoice 模型")
        model_label.SetFont(self._font(9, True))
        model_row.Add(model_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 10)
        self.model_picker = wx.TextCtrl(
            settings_panel,
            value=(
                BUNDLED_MODEL_LABEL
                if self._uses_bundled_model_default
                and getattr(sys, "frozen", False)
                else str(self.config.model_path)
            ),
        )
        self.model_browse_button = wx.Button(settings_panel, label="选择")
        model_row.Add(self.model_picker, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        model_row.Add(
            self.model_browse_button,
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            18,
        )

        worker_label = wx.StaticText(settings_panel, label="工作进程")
        worker_label.SetFont(self._font(9, True))
        model_row.Add(worker_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.workers_choice = wx.Choice(settings_panel, choices=("1 路", "2 路"))
        self.workers_choice.SetSelection(self.config.workers - 1)
        model_row.Add(self.workers_choice, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 16)

        batch_label = wx.StaticText(settings_panel, label="批大小")
        batch_label.SetFont(self._font(9, True))
        model_row.Add(batch_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.batch_size_spin = wx.SpinCtrl(
            settings_panel,
            min=4,
            max=16,
            initial=self.config.batch_size,
            size=(60, -1),
        )
        model_row.Add(self.batch_size_spin, 0, wx.ALIGN_CENTER_VERTICAL)
        settings_box.Add(model_row, 0, wx.EXPAND | wx.ALL, 10)

        vad_row = wx.BoxSizer(wx.HORIZONTAL)
        vad_label = wx.StaticText(settings_panel, label="VAD 阈值")
        vad_label.SetFont(self._font(9, True))
        vad_row.Add(vad_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        self.vad_threshold_spin = wx.SpinCtrlDouble(
            settings_panel,
            min=0.50,
            max=0.65,
            initial=self.config.vad_threshold,
            inc=0.01,
            size=(80, -1),
        )
        self.vad_threshold_spin.SetDigits(2)
        vad_row.Add(
            self.vad_threshold_spin,
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            18,
        )

        max_speech_label = wx.StaticText(settings_panel, label="最大语音段")
        max_speech_label.SetFont(self._font(9, True))
        vad_row.Add(max_speech_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        self.max_speech_spin = wx.SpinCtrlDouble(
            settings_panel,
            min=10.0,
            max=28.0,
            initial=self.config.vad_max_speech_duration,
            inc=0.5,
            size=(80, -1),
        )
        self.max_speech_spin.SetDigits(1)
        vad_row.Add(self.max_speech_spin, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        vad_row.Add(
            wx.StaticText(settings_panel, label="秒"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            18,
        )

        language_label = wx.StaticText(settings_panel, label="识别语言")
        language_label.SetFont(self._font(9, True))
        vad_row.Add(language_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        self.language_choice = wx.Choice(
            settings_panel,
            choices=[label for label, _code in LANGUAGE_OPTIONS],
        )
        language_codes = [code for _label, code in LANGUAGE_OPTIONS]
        self.language_choice.SetSelection(
            language_codes.index(self.config.language)
            if self.config.language in language_codes
            else 0
        )
        vad_row.Add(self.language_choice, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 18)

        self.force_check = wx.CheckBox(
            settings_panel,
            label="强制重跑已有有效 SRT",
        )
        vad_row.Add(self.force_check, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 18)

        retry_label = wx.StaticText(settings_panel, label="失败重试")
        retry_label.SetFont(self._font(9, True))
        vad_row.Add(retry_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.retry_count = wx.SpinCtrl(
            settings_panel,
            min=0,
            max=3,
            initial=self.config.max_retries,
            size=(60, -1),
        )
        vad_row.Add(self.retry_count, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        vad_row.Add(wx.StaticText(settings_panel, label="次"), 0)
        settings_box.Add(vad_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        rules_row = wx.BoxSizer(wx.HORIZONTAL)
        rules_label = wx.StaticText(settings_panel, label="后处理规则")
        rules_label.SetFont(self._font(9, True))
        rules_row.Add(
            rules_label,
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            14,
        )
        self.postprocess_picker = wx.TextCtrl(
            settings_panel,
            value=(
                str(self.config.postprocess_rules_path)
                if self.config.postprocess_rules_path is not None
                else ""
            ),
        )
        self.postprocess_browse_button = wx.Button(
            settings_panel,
            label="选择",
        )
        rules_row.Add(
            self.postprocess_picker,
            1,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            8,
        )
        rules_row.Add(
            self.postprocess_browse_button,
            0,
            wx.ALIGN_CENTER_VERTICAL,
        )
        settings_box.Add(
            rules_row,
            0,
            wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM,
            10,
        )

        llm_row = wx.BoxSizer(wx.HORIZONTAL)
        llm_label = wx.StaticText(settings_panel, label="LLM 自动裁判")
        llm_label.SetFont(self._font(9, True))
        llm_row.Add(
            llm_label,
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            12,
        )
        self.llm_api_base_picker = wx.TextCtrl(
            settings_panel,
            value=self.config.llm_api_base,
        )
        self.llm_model_picker = wx.TextCtrl(
            settings_panel,
            value=self.config.llm_model,
            size=(160, -1),
        )
        self.llm_api_key_picker = wx.TextCtrl(
            settings_panel,
            value=self.config.llm_api_key,
            size=(180, -1),
            style=wx.TE_PASSWORD,
        )
        self.llm_timeout_spin = wx.SpinCtrlDouble(
            settings_panel,
            min=5.0,
            max=300.0,
            initial=self.config.llm_timeout,
            inc=5.0,
            size=(70, -1),
        )
        self.llm_timeout_spin.SetDigits(0)
        self.candidate_auto_merge_check = wx.CheckBox(
            settings_panel,
            label="全自动合入",
        )
        self.candidate_auto_merge_check.SetValue(
            self.config.candidate_auto_merge
        )
        llm_row.Add(
            wx.StaticText(settings_panel, label="Base"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        llm_row.Add(
            self.llm_api_base_picker,
            1,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            8,
        )
        llm_row.Add(
            wx.StaticText(settings_panel, label="模型"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        llm_row.Add(
            self.llm_model_picker,
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            8,
        )
        llm_row.Add(
            wx.StaticText(settings_panel, label="Key"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        llm_row.Add(
            self.llm_api_key_picker,
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            10,
        )
        llm_row.Add(
            wx.StaticText(settings_panel, label="超时"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        llm_row.Add(
            self.llm_timeout_spin,
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            10,
        )
        llm_row.Add(
            self.candidate_auto_merge_check,
            0,
            wx.ALIGN_CENTER_VERTICAL,
        )
        settings_box.Add(
            llm_row,
            0,
            wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM,
            10,
        )

        error_row = wx.BoxSizer(wx.HORIZONTAL)
        error_label = wx.StaticText(settings_panel, label="错误日志")
        error_label.SetFont(self._font(9, True))
        error_row.Add(error_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 14)
        self.error_log_picker = wx.TextCtrl(
            settings_panel,
            value=str(self.config.error_log_path),
        )
        self.error_log_browse_button = wx.Button(settings_panel, label="选择")
        error_row.Add(self.error_log_picker, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        error_row.Add(self.error_log_browse_button, 0, wx.ALIGN_CENTER_VERTICAL)
        settings_box.Add(
            error_row,
            0,
            wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM,
            10,
        )
        main.Add(settings_box, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 14)

        action_row = wx.BoxSizer(wx.HORIZONTAL)
        self.start_button = wx.Button(panel, label="开始批量转写")
        self.start_button.SetFont(self._font(10, True))
        self.start_button.SetMinSize((150, 36))
        self.stop_button = wx.Button(panel, label="停止队列")
        self.stop_button.SetMinSize((110, 36))
        self.stop_button.Disable()
        self.mine_button = wx.Button(panel, label="挖掘本次候选")
        self.mine_button.SetMinSize((140, 36))
        self.history_mine_button = wx.Button(
            panel,
            label="扫描历史目录",
        )
        self.history_mine_button.SetMinSize((140, 36))
        action_row.Add(self.start_button, 0, wx.RIGHT, 8)
        action_row.Add(self.stop_button, 0, wx.RIGHT, 8)
        action_row.Add(self.mine_button, 0, wx.RIGHT, 8)
        action_row.Add(self.history_mine_button, 0)
        action_row.AddStretchSpacer()
        self.progress_text = wx.StaticText(panel, label="0 / 0")
        self.progress_text.SetForegroundColour(wx.Colour("#607080"))
        action_row.Add(
            self.progress_text,
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            10,
        )
        self.gauge = wx.Gauge(panel, range=1, size=(300, 18))
        action_row.Add(self.gauge, 0, wx.ALIGN_CENTER_VERTICAL)
        main.Add(action_row, 0, wx.EXPAND | wx.ALL, 14)

        self.status_label = wx.StaticText(panel, label="等待添加文件")
        self.status_label.SetForegroundColour(wx.Colour("#607080"))
        self.status_label.SetFont(self._font(9))
        main.Add(self.status_label, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 18)

        log_box = wx.StaticBoxSizer(wx.VERTICAL, panel, "运行日志")
        log_panel = log_box.GetStaticBox()
        log_panel.SetBackgroundColour(wx.Colour("#ffffff"))
        log_panel.SetFont(self._font(10, True))
        self.log_text = wx.TextCtrl(
            log_panel,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2 | wx.BORDER_NONE,
        )
        self.log_text.SetBackgroundColour(wx.Colour("#f7f9fb"))
        self.log_text.SetForegroundColour(wx.Colour("#1f2937"))
        self.log_text.SetDefaultStyle(
            wx.TextAttr(wx.Colour("#1f2937"), wx.Colour("#f7f9fb"))
        )
        self.log_text.SetFont(
            wx.Font(
                9,
                wx.FONTFAMILY_TELETYPE,
                wx.FONTSTYLE_NORMAL,
                wx.FONTWEIGHT_NORMAL,
                faceName="Consolas",
            )
        )
        log_box.Add(self.log_text, 1, wx.EXPAND | wx.ALL, 8)
        main.Add(log_box, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 14)

        self.add_files_button.Bind(wx.EVT_BUTTON, self._add_files)
        self.add_folder_button.Bind(wx.EVT_BUTTON, self._add_folder)
        self.remove_button.Bind(wx.EVT_BUTTON, self._remove_selected)
        self.clear_button.Bind(wx.EVT_BUTTON, self._clear_files)
        self.retry_button.Bind(wx.EVT_BUTTON, self._retry_failed)
        self.up_button.Bind(wx.EVT_BUTTON, lambda _event: self._move_selected(-1))
        self.down_button.Bind(wx.EVT_BUTTON, lambda _event: self._move_selected(1))
        self.model_browse_button.Bind(wx.EVT_BUTTON, self._browse_model)
        self.postprocess_browse_button.Bind(
            wx.EVT_BUTTON,
            self._browse_postprocess_rules,
        )
        self.error_log_browse_button.Bind(wx.EVT_BUTTON, self._browse_error_log)
        self.start_button.Bind(wx.EVT_BUTTON, self._start_batch)
        self.stop_button.Bind(wx.EVT_BUTTON, self._stop_batch)
        self.mine_button.Bind(
            wx.EVT_BUTTON,
            self._mine_current_candidates,
        )
        self.history_mine_button.Bind(
            wx.EVT_BUTTON,
            self._mine_history_candidates,
        )

    def _editable_widgets(self) -> list[wx.Window]:
        return [
            self.remove_button,
            self.clear_button,
            self.retry_button,
            self.up_button,
            self.down_button,
            self.model_picker,
            self.model_browse_button,
            self.workers_choice,
            self.batch_size_spin,
            self.vad_threshold_spin,
            self.max_speech_spin,
            self.language_choice,
            self.force_check,
            self.retry_count,
            self.postprocess_picker,
            self.postprocess_browse_button,
            self.llm_api_base_picker,
            self.llm_model_picker,
            self.llm_api_key_picker,
            self.llm_timeout_spin,
            self.candidate_auto_merge_check,
            self.error_log_picker,
            self.error_log_browse_button,
            self.mine_button,
            self.history_mine_button,
        ]

    def _set_running(self, running: bool) -> None:
        self.running = running
        for widget in self._editable_widgets():
            widget.Enable(not running)
        self.add_files_button.Enable(True)
        self.add_folder_button.Enable(True)
        self.start_button.Enable(not running)
        self.stop_button.Enable(running)
        self.mine_button.Enable(not running and not self.mining)
        self.history_mine_button.Enable(not running and not self.mining)

    def _add_files(self, _event=None) -> None:
        dialog = wx.FileDialog(
            self,
            message="选择要转写的音视频文件",
            wildcard=WILDCARD,
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST | wx.FD_MULTIPLE,
        )
        if dialog.ShowModal() == wx.ID_OK:
            self._add_paths([Path(path) for path in dialog.GetPaths()])
        dialog.Destroy()

    def _add_folder(self, _event=None) -> None:
        dialog = wx.DirDialog(
            self,
            message="选择包含音视频的文件夹",
            style=wx.DD_DEFAULT_STYLE | wx.DD_DIR_MUST_EXIST,
        )
        if dialog.ShowModal() != wx.ID_OK:
            dialog.Destroy()
            return
        directory = Path(dialog.GetPath())
        dialog.Destroy()
        files = [
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if files:
            self._add_paths(sorted(files, key=lambda path: str(path).lower()))
        else:
            wx.MessageBox("所选文件夹中没有可处理的音视频。", APP_TITLE)

    def _add_paths(self, paths: list[Path]) -> None:
        existing = {str(row.source).lower() for row in self.rows}
        new_rows: list[QueueRow] = []
        for path in paths:
            resolved = path.resolve()
            if (
                not resolved.is_file()
                or resolved.suffix.lower() not in SUPPORTED_EXTENSIONS
                or str(resolved).lower() in existing
            ):
                continue
            row = QueueRow(source=resolved)
            self.rows.append(row)
            new_rows.append(row)
            existing.add(str(resolved).lower())

        if not new_rows:
            self._update_summary()
            return
        self._refresh_list()
        self._append_log(f"已加入 {len(new_rows)} 个文件。")
        for row in new_rows:
            self.duration_requests.put((id(row), row.source))
        if self.running and self.processor is not None:
            accepted = self.processor.add_items(
                [(id(row), row.source) for row in new_rows]
            )
            if accepted:
                self.running_total += accepted
                self.gauge.SetRange(max(self.running_total, 1))
                self.progress_text.SetLabel(
                    f"{len(self.terminal_row_ids)} / {self.running_total}"
                )
                self.status_label.SetLabel(
                    f"运行中，已动态追加 {accepted} 个任务"
                )
        self._update_summary()

    def _selected_indexes(self) -> list[int]:
        selected: list[int] = []
        index = self.list_ctrl.GetFirstSelected()
        while index != -1:
            selected.append(index)
            index = self.list_ctrl.GetNextSelected(index)
        return selected

    def _remove_selected(self, _event=None) -> None:
        for index in reversed(self._selected_indexes()):
            if 0 <= index < len(self.rows):
                self.rows.pop(index)
        self._refresh_list()
        self._update_summary()

    def _clear_files(self, _event=None) -> None:
        self.rows.clear()
        self.results.clear()
        self._refresh_list()
        self.gauge.SetValue(0)
        self._update_summary()

    def _move_selected(self, offset: int) -> None:
        selected = sorted(self._selected_indexes())
        if not selected:
            return
        selected_rows = [self.rows[index] for index in selected]
        for index in reversed(selected):
            self.rows.pop(index)
        new_index = max(0, min(len(self.rows), selected[0] + offset))
        for row in selected_rows:
            self.rows.insert(new_index, row)
            new_index += 1
        self._refresh_list()

    def _refresh_list(self) -> None:
        self.list_ctrl.DeleteAllItems()
        self.row_index = {id(row): index for index, row in enumerate(self.rows)}
        for index, row in enumerate(self.rows, 1):
            item = self.list_ctrl.InsertItem(
                self.list_ctrl.GetItemCount(),
                str(index),
            )
            self.list_ctrl.SetItem(item, 1, row.source.name)
            self.list_ctrl.SetItem(item, 2, row.duration)
            self.list_ctrl.SetItem(item, 3, str(row.source.parent))
            self.list_ctrl.SetItem(item, 4, row.status_text)
            self._color_row(item, row.status)

    def _color_row(self, index: int, status: str) -> None:
        colours = {
            "等待中": "#4a5866",
            "处理中": "#0b67b2",
            "完成": "#147a3d",
            "已跳过": "#5b6b46",
            "失败": "#b42318",
            "已取消": "#7a6a52",
        }
        self.list_ctrl.SetItemTextColour(
            index,
            wx.Colour(colours.get(status, "#263442")),
        )

    @staticmethod
    def _format_status_text(state: str, detail: str) -> str:
        if state == "处理中":
            return f"处理中 · {detail}" if detail else state
        if state == "等待中":
            return f"等待中 · {detail}" if detail else state
        if state in {"失败", "已跳过"}:
            return f"{state} · {detail}" if detail and detail != state else state
        return state

    def _update_summary(self) -> None:
        total = len(self.rows)
        self.status_label.SetLabel(
            f"队列共 {total} 个文件" if total else "等待添加文件"
        )
        if not self.running:
            self.gauge.SetRange(max(total, 1))
            self.gauge.SetValue(0)
            self.progress_text.SetLabel(f"0 / {total}")

    def _browse_model(self, _event=None) -> None:
        dialog = wx.FileDialog(
            self,
            message="选择 SenseVoice ONNX 模型",
            wildcard="ONNX 模型|*.onnx|所有文件|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        )
        if dialog.ShowModal() == wx.ID_OK:
            self.model_picker.SetValue(dialog.GetPath())
        dialog.Destroy()

    def _browse_error_log(self, _event=None) -> None:
        dialog = wx.FileDialog(
            self,
            message="选择 batch_errors.log 保存位置",
            defaultFile="batch_errors.log",
            wildcard="日志文件|*.log|所有文件|*.*",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        )
        if dialog.ShowModal() == wx.ID_OK:
            self.error_log_picker.SetValue(dialog.GetPath())
        dialog.Destroy()

    def _browse_postprocess_rules(self, _event=None) -> None:
        dialog = wx.FileDialog(
            self,
            message="选择后处理规则 JSON",
            wildcard="JSON 规则|*.json|所有文件|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        )
        if dialog.ShowModal() == wx.ID_OK:
            self.postprocess_picker.SetValue(dialog.GetPath())
        dialog.Destroy()

    def _retry_failed(self, _event=None) -> None:
        if self.running:
            return
        failed_rows = [row for row in self.rows if row.status == "失败"]
        if not failed_rows:
            wx.MessageBox("当前没有失败任务。", APP_TITLE, wx.ICON_INFORMATION)
            return
        for row in failed_rows:
            row.status = "等待中"
            row.status_text = "等待中"
            self.results.pop(id(row), None)
        self._refresh_list()
        self._start_batch(rows_to_run=failed_rows)

    def _build_config(self) -> BatchConfig:
        selection = self.language_choice.GetSelection()
        language = (
            LANGUAGE_OPTIONS[selection][1]
            if 0 <= selection < len(LANGUAGE_OPTIONS)
            else "zh"
        )
        model_value = self.model_picker.GetValue().strip()
        model_path = (
            self.config.model_path
            if model_value == BUNDLED_MODEL_LABEL
            else Path(model_value)
        )
        rules_value = self.postprocess_picker.GetValue().strip()
        postprocess_rules_path: Path | None = None
        if rules_value:
            postprocess_rules_path = Path(rules_value).expanduser()
            if not postprocess_rules_path.is_absolute():
                postprocess_rules_path = (
                    application_dir(self.root_dir)
                    / postprocess_rules_path
                ).resolve()
        config = BatchConfig(
            model_path=model_path,
            tokens_path=self.config.tokens_path,
            vad_model_path=self.config.vad_model_path,
            error_log_path=Path(self.error_log_picker.GetValue().strip()),
            workers=self.workers_choice.GetSelection() + 1,
            batch_size=self.batch_size_spin.GetValue(),
            vad_threshold=self.vad_threshold_spin.GetValue(),
            vad_min_speech_duration=self.config.vad_min_speech_duration,
            vad_min_silence_duration=self.config.vad_min_silence_duration,
            vad_max_speech_duration=self.max_speech_spin.GetValue(),
            hard_max_speech_duration=(
                self.config.hard_max_speech_duration
            ),
            pcm_block_seconds=self.config.pcm_block_seconds,
            language=language,
            dynaudnorm=self.config.dynaudnorm,
            postprocess_rules_path=postprocess_rules_path,
            candidate_target_words=self.config.candidate_target_words,
            candidate_auto_merge=(
                self.candidate_auto_merge_check.GetValue()
            ),
            llm_api_base=self.llm_api_base_picker.GetValue().strip(),
            llm_api_key=self.llm_api_key_picker.GetValue().strip(),
            llm_model=self.llm_model_picker.GetValue().strip(),
            llm_timeout=self.llm_timeout_spin.GetValue(),
            force=self.force_check.GetValue(),
            max_retries=self.retry_count.GetValue(),
        )
        return config.normalize()

    def _start_batch(
        self,
        _event=None,
        rows_to_run: list[QueueRow] | None = None,
    ) -> None:
        if self.running or self.mining:
            return
        if not self.rows:
            wx.MessageBox("请先添加音视频文件。", APP_TITLE, wx.ICON_WARNING)
            return
        batch_rows = list(rows_to_run) if rows_to_run else list(self.rows)
        if not batch_rows:
            return

        config = self._build_config()
        for path in (config.model_path, config.tokens_path, config.vad_model_path):
            if not path.is_file():
                wx.MessageBox(f"文件不存在：\n{path}", APP_TITLE, wx.ICON_ERROR)
                return
        if (
            config.postprocess_rules_path is not None
            and not config.postprocess_rules_path.is_file()
        ):
            wx.MessageBox(
                f"后处理规则不存在：\n{config.postprocess_rules_path}",
                APP_TITLE,
                wx.ICON_ERROR,
            )
            return

        if rows_to_run is None:
            self.results.clear()
        else:
            for row in batch_rows:
                self.results.pop(id(row), None)
        self.terminal_row_ids.clear()
        self.cancel_event = threading.Event()
        for row in batch_rows:
            row.status = "等待中"
            row.status_text = "等待中"
        self._refresh_list()

        self.running_total = len(batch_rows)
        self.batch_started_at = time.perf_counter()
        self.gauge.SetRange(max(self.running_total, 1))
        self.gauge.SetValue(0)
        self.progress_text.SetLabel(f"0 / {self.running_total}")
        self._set_running(True)
        self._append_log(
            f"\n开始纯 CPU 批量转写：{self.running_total} 个文件，"
            f"{config.workers} 路 × {config.num_threads} 线程，"
            f"batch_size={config.batch_size}，"
            f"VAD={config.vad_threshold:.2f}，"
            f"language={config.language}，"
            f"dynaudnorm={config.dynaudnorm}，"
            f"hard_max={config.hard_max_speech_duration}。"
        )

        processor = ExclusiveBatchProcessor(
            root=self.root_dir,
            config=config,
            cancel_event=self.cancel_event,
            log_callback=lambda text: self.events.put(("log", text)),
            status_callback=lambda row_id, state, stage: self.events.put(
                ("status", row_id, state, stage)
            ),
            result_callback=lambda row_id, result: self.events.put(
                ("result", row_id, result)
            ),
        )
        self.processor = processor
        self.worker_thread = threading.Thread(
            target=self._run_worker,
            args=(processor, [(id(row), row.source) for row in batch_rows]),
            name="exclusive-batch-controller",
            daemon=True,
        )
        self.worker_thread.start()

    def _run_worker(
        self,
        processor: ExclusiveBatchProcessor,
        initial_items: list[tuple[int, Path]],
    ) -> None:
        try:
            results = processor.run(initial_items)
            self.events.put(("batch_done", results, None))
        except Exception as exc:
            self.events.put(("batch_done", None, str(exc)))

    def _stop_batch(self, _event=None) -> None:
        if not self.running:
            return
        self.cancel_event.set()
        self.stop_button.Disable()
        self.status_label.SetLabel("正在停止并清理 FFmpeg")
        self._append_log("\n已请求停止，正在终止当前流式处理。")

    def _mine_current_candidates(self, _event=None) -> None:
        if self.running or self.mining:
            return
        srt_files = sorted(
            {
                item.srt.resolve()
                for item in self.results.values()
                if item.srt is not None and item.srt.is_file()
            }
        )
        if not srt_files:
            wx.MessageBox(
                "当前没有已完成的 SRT。请先转录，或使用“扫描历史目录”。",
                APP_TITLE,
                wx.ICON_INFORMATION,
            )
            return
        self._start_candidate_mining(
            srt_files=srt_files,
            srt_dir=None,
            source_label="本次批量结果",
            output_suffix="current",
        )

    def _mine_history_candidates(self, _event=None) -> None:
        if self.running or self.mining:
            return
        default_dir = str(self.root_dir)
        completed = [
            item.srt
            for item in self.results.values()
            if item.srt is not None and item.srt.is_file()
        ]
        if completed:
            default_dir = str(completed[-1].parent)
        dialog = wx.DirDialog(
            self,
            message="选择历史 SRT 目录（支持递归扫描）",
            defaultPath=default_dir,
            style=wx.DD_DEFAULT_STYLE | wx.DD_DIR_MUST_EXIST,
        )
        if dialog.ShowModal() != wx.ID_OK:
            dialog.Destroy()
            return
        srt_dir = Path(dialog.GetPath()).resolve()
        dialog.Destroy()
        self._start_candidate_mining(
            srt_files=None,
            srt_dir=srt_dir,
            source_label=str(srt_dir),
            output_suffix="history",
        )

    def _start_candidate_mining(
        self,
        srt_files: list[Path] | None,
        srt_dir: Path | None,
        source_label: str,
        output_suffix: str,
    ) -> None:
        words_dialog = wx.TextEntryDialog(
            self,
            "输入目标词，逗号分隔；可留空仅做无监督挖掘",
            "候选错词目标词",
            ",".join(self.config.candidate_target_words),
        )
        if words_dialog.ShowModal() != wx.ID_OK:
            words_dialog.Destroy()
            return
        targets = list(
            dict.fromkeys(
                word.strip()
                for word in re.split(
                    r"[,，]",
                    words_dialog.GetValue(),
                )
                if word.strip()
            )
        )
        words_dialog.Destroy()
        self.config.candidate_target_words = targets

        rules_value = self.postprocess_picker.GetValue().strip()
        rules_path = Path(rules_value).expanduser() if rules_value else None
        if rules_path is not None and not rules_path.is_absolute():
            rules_path = (
                application_dir(self.root_dir) / rules_path
            ).resolve()
        if (
            rules_path is not None
            and rules_path.exists()
            and not rules_path.is_file()
        ):
            wx.MessageBox(
                f"规则路径不是文件：\n{rules_path}",
                APP_TITLE,
                wx.ICON_ERROR,
            )
            return

        llm_api_base = self.llm_api_base_picker.GetValue().strip()
        llm_api_key = self.llm_api_key_picker.GetValue().strip()
        llm_model = self.llm_model_picker.GetValue().strip()
        llm_timeout = self.llm_timeout_spin.GetValue()
        auto_merge = self.candidate_auto_merge_check.GetValue()
        output_dir = (
            application_dir(self.root_dir)
            / "tmp"
            / "rule-mining"
            / (
                time.strftime("%Y%m%d_%H%M%S")
                + f"_{output_suffix}"
            )
        )
        self.mining = True
        self.mine_button.Disable()
        self.history_mine_button.Disable()
        self.start_button.Disable()
        self.status_label.SetLabel("正在扫描 SRT，不会修改原始文件")
        self._append_log(
            f"\n开始挖掘错词候选：{source_label}\n"
            f"输出目录：{output_dir}"
        )

        def run_mining() -> None:
            mined_result = None
            try:
                progress = lambda message: self.events.put(
                    ("mining_log", message)
                )
                if srt_files is not None:
                    mined_result = mine_srt_files(
                        srt_files=srt_files,
                        rules_path=rules_path,
                        target_words=targets,
                        output_dir=output_dir,
                        source_label=source_label,
                        progress=progress,
                    )
                else:
                    assert srt_dir is not None
                    mined_result = mine_srt_history(
                        srt_dir=srt_dir,
                        rules_path=rules_path,
                        target_words=targets,
                        output_dir=output_dir,
                        progress=progress,
                    )
                result = mined_result
                assert result is not None
                result["auto_merge_requested"] = auto_merge
                result["llm_enabled"] = bool(
                    llm_api_base and llm_model
                )
                if result["llm_enabled"]:
                    progress("LLM 正在审校 Tier B 候选...")
                    judged = judge_candidates(
                        candidates=result["review_candidates"],
                        corpus_texts=result["corpus_texts"],
                        api_base=llm_api_base,
                        api_key=llm_api_key,
                        model=llm_model,
                        timeout=llm_timeout,
                        known_targets=result.get("target_words", []),
                    )
                    approved = {
                        item["id"]: item
                        for item in judged["approved"]
                    }
                    rejected = {
                        item["id"]: item
                        for item in judged["rejected"]
                    }
                    review = []
                    for candidate in result["review_candidates"]:
                        replacement = approved.get(candidate["id"])
                        if replacement is not None:
                            review.append(
                                {
                                    **replacement,
                                    "approved": True,
                                }
                            )
                        elif candidate["id"] not in rejected:
                            review.append(candidate)
                    result["review_candidates"] = review
                    result["llm_rejected_candidates"] = list(
                        rejected.values()
                    )
                    rejection_path = output_dir / "llm_judge.json"
                    rejection_path.write_text(
                        json.dumps(
                            judged,
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    result["llm_judge_path"] = str(rejection_path)
                    if rules_path is not None and rejected:
                        ignored_result = add_ignored_candidates(
                            rules_path,
                            rejected.values(),
                        )
                        result["llm_ignored_added"] = ignored_result["added"]
                else:
                    result["llm_rejected_candidates"] = []
                    result["llm_ignored_added"] = 0
                self.events.put(("mining_done", result, None))
            except Exception as exc:
                if mined_result is not None:
                    mined_result["llm_error"] = str(exc)
                    mined_result["auto_merge_requested"] = False
                    self.events.put(("mining_done", mined_result, None))
                else:
                    self.events.put(("mining_done", None, str(exc)))

        threading.Thread(
            target=run_mining,
            name="candidate-mining-worker",
            daemon=True,
        ).start()

    def _handle_mining_done(
        self,
        result: dict | None,
        error: str | None,
    ) -> None:
        self.mining = False
        self.mine_button.Enable(not self.running)
        self.history_mine_button.Enable(not self.running)
        self.start_button.Enable(not self.running)
        if error:
            self.status_label.SetLabel("候选错词挖掘失败")
            self._append_log(f"候选错词挖掘失败：{error}")
            wx.MessageBox(error, APP_TITLE, wx.ICON_ERROR)
            return
        assert result is not None
        summary = (
            "候选错词挖掘完成："
            f"{result['srt_files']} 个 SRT，"
            f"{result['cue_count']} 条字幕；"
            f"Tier A {result.get('tier_a_count', 0)} 条，"
            f"Tier B {result.get('tier_b_count', 0)} 条。\n"
            f"输出目录：{result['output_dir']}"
        )
        self.status_label.SetLabel("候选挖掘完成，等待规则审核")
        self._append_log(summary)
        if result.get("ignored_filtered_count"):
            self._append_log(
                "已按 ignored_candidates.json 跳过 "
                f"{result['ignored_filtered_count']} 条历史候选。"
            )
        if result.get("llm_error"):
            self._append_log(
                f"LLM 自动裁判失败，已退回人工审核：{result['llm_error']}"
            )

        rules_path = (
            Path(result["rules_path"])
            if result.get("rules_path")
            else None
        )
        auto_merge = bool(
            rules_path is not None
            and not result.get("llm_error")
            and (
                result.get("llm_enabled")
                or result.get("auto_merge_requested")
            )
        )
        if auto_merge:
            self._auto_merge_candidates(result, rules_path)
            return
        self._show_candidate_review(result, rules_path)

    def _show_candidate_review(
        self,
        result: dict,
        rules_path: Path | None,
    ) -> None:
        candidates = list(result.get("review_candidates") or [])
        dialog = CandidateReviewDialog(self, candidates, rules_path)
        try:
            modal_result = dialog.ShowModal()
            action = dialog.action
            selected_ids = set(dialog.selected_ids)
            unselected_ids = set(dialog.unselected_ids)
        finally:
            dialog.Destroy()
        if modal_result != wx.ID_OK or action is None:
            return
        if rules_path is None:
            wx.MessageBox(
                "本次未配置正式规则文件，保持完全只读。",
                APP_TITLE,
                wx.ICON_INFORMATION,
            )
            return
        try:
            if action == "merge":
                rules = [
                    candidate["rule"]
                    for candidate in candidates
                    if candidate["id"] in selected_ids
                    and candidate.get("rule") is not None
                ]
                if not rules:
                    wx.MessageBox(
                        "选中项中没有可执行规则。",
                        APP_TITLE,
                        wx.ICON_INFORMATION,
                    )
                    return
                merge_result = merge_postprocess_rules(rules_path, rules)
                self._write_merge_audit(
                    result,
                    {"action": action, "result": merge_result},
                )
                self._show_merge_summary(
                    (
                        f"已合并 {merge_result['added']} 条新规则，"
                        f"当前共 {merge_result['total']} 条。\n\n"
                        f"备份：\n{merge_result['backup'] or '原文件不存在，本次新建'}"
                    ),
                    can_rollback=True,
                    rules_path=rules_path,
                )
            elif action == "ignore":
                ignored = [
                    candidate
                    for candidate in candidates
                    if candidate["id"] in unselected_ids
                ]
                ignore_result = add_ignored_candidates(
                    rules_path,
                    ignored,
                )
                self._write_merge_audit(
                    result,
                    {"action": action, "result": ignore_result},
                )
                wx.MessageBox(
                    "已加入忽略名单："
                    f"{ignore_result['added']} 条；"
                    f"当前共 {ignore_result['total']} 条。\n\n"
                    f"{ignore_result['path']}",
                    APP_TITLE,
                    wx.ICON_INFORMATION,
                )
            elif action == "rollback":
                rollback_result = rollback_last_merge(rules_path)
                self._write_merge_audit(
                    result,
                    {"action": action, "result": rollback_result},
                )
                wx.MessageBox(
                    "已恢复最近一次备份：\n"
                    f"{rollback_result['restored_from']}",
                    APP_TITLE,
                    wx.ICON_INFORMATION,
                )
        except Exception as exc:
            self._write_merge_audit(
                result,
                {"action": action, "error": str(exc)},
            )
            wx.MessageBox(
                f"规则操作失败：\n{exc}",
                APP_TITLE,
                wx.ICON_ERROR,
            )

    def _auto_merge_candidates(
        self,
        result: dict,
        rules_path: Path,
    ) -> None:
        candidates = list(result.get("review_candidates") or [])
        rules = [
            candidate["rule"]
            for candidate in candidates
            if candidate.get("approved")
            and candidate.get("rule") is not None
        ]
        rejected_count = len(
            result.get("llm_rejected_candidates") or []
        )
        ignored_count = int(result.get("llm_ignored_added") or 0)
        if not rules:
            self._write_merge_audit(
                result,
                {
                    "action": "auto_merge",
                    "added": 0,
                    "rejected_ignored": ignored_count,
                },
            )
            self._show_merge_summary(
                (
                    "本次没有可安全自动合入的规则。\n"
                    f"LLM 驳回/本地校验拦截 {rejected_count} 条，"
                    f"新写入忽略名单 {ignored_count} 条。"
                ),
                can_rollback=False,
                rules_path=rules_path,
            )
            return
        try:
            merge_result = merge_postprocess_rules(rules_path, rules)
        except Exception as exc:
            self._write_merge_audit(
                result,
                {"action": "auto_merge", "error": str(exc)},
            )
            wx.MessageBox(
                f"自动合入失败，正式规则未改动：\n{exc}",
                APP_TITLE,
                wx.ICON_ERROR,
            )
            return
        self._write_merge_audit(
            result,
            {
                "action": "auto_merge",
                "result": merge_result,
                "rejected_ignored": ignored_count,
            },
        )
        self._show_merge_summary(
            (
                f"自动合入完成：新增 {merge_result['added']} 条，"
                f"当前共 {merge_result['total']} 条。\n"
                f"LLM 驳回/本地校验拦截 {rejected_count} 条，"
                f"新写入忽略名单 {ignored_count} 条。\n\n"
                f"备份：{merge_result['backup'] or '原文件不存在，本次新建'}"
            ),
            can_rollback=True,
            rules_path=rules_path,
        )

    def _show_merge_summary(
        self,
        summary: str,
        can_rollback: bool,
        rules_path: Path,
    ) -> None:
        dialog = MergeSummaryDialog(self, summary, can_rollback)
        try:
            dialog.ShowModal()
            rollback_requested = dialog.rollback_requested
        finally:
            dialog.Destroy()
        if rollback_requested:
            try:
                rollback_result = rollback_last_merge(rules_path)
            except Exception as exc:
                wx.MessageBox(
                    f"撤销失败：\n{exc}",
                    APP_TITLE,
                    wx.ICON_ERROR,
                )
                return
            wx.MessageBox(
                "已撤销上次合入：\n"
                f"{rollback_result['restored_from']}",
                APP_TITLE,
                wx.ICON_INFORMATION,
            )

    @staticmethod
    def _write_merge_audit(
        result: dict,
        payload: dict,
    ) -> None:
        output_dir = Path(result["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        audit_path = output_dir / "merge_audit.jsonl"
        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            **payload,
        }
        with audit_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    def _handle_status(self, row_id: int, state: str, detail: str) -> None:
        index = self.row_index.get(row_id)
        if index is None or index >= len(self.rows):
            return
        row = self.rows[index]
        row.status = state
        row.status_text = self._format_status_text(state, detail)
        self.list_ctrl.SetItem(index, 4, row.status_text)
        self._color_row(index, state)
        if state in {"完成", "已跳过", "失败", "已取消"}:
            self.terminal_row_ids.add(row_id)
            self.gauge.SetValue(len(self.terminal_row_ids))
        self.progress_text.SetLabel(
            f"{len(self.terminal_row_ids)} / {self.running_total}"
        )
        if state == "失败":
            self._append_log(f"失败：{row.source} — {detail}")
        elif state == "已跳过":
            self._append_log(f"[SKIP] {row.source}")

    def _handle_done(
        self,
        results: dict[int, BatchItemResult] | None,
        error: str | None,
    ) -> None:
        self._set_running(False)
        self.processor = None
        if error:
            self.status_label.SetLabel("批处理异常结束")
            self._append_log(f"批处理异常：{error}")
            wx.MessageBox(error, APP_TITLE, wx.ICON_ERROR)
            return
        assert results is not None
        self.results.update(results)
        values = list(results.values())
        completed = sum(item.state == "完成" for item in values)
        skipped = sum(item.state == "已跳过" for item in values)
        failed = sum(item.state == "失败" for item in values)
        cancelled = sum(item.state == "已取消" for item in values)
        total_elapsed = (
            time.perf_counter() - self.batch_started_at
            if self.batch_started_at is not None
            else 0.0
        )
        summary = (
            f"处理结束：成功 {completed}，跳过 {skipped}，失败 {failed}，"
            f"取消 {cancelled}，累计处理 {total_elapsed:.1f} 秒"
        )
        self.status_label.SetLabel(summary)
        self._append_log(f"\n{summary}")

    def _open_row_result(self, event) -> None:
        index = event.GetIndex()
        if 0 <= index < len(self.rows):
            os.startfile(str(self.rows[index].source.parent))

    def _append_log(self, text: str) -> None:
        text = text.strip("\r\n")
        if not text:
            return
        foreground = (
            "#b42318"
            if any(word in text for word in ("失败", "错误", "异常"))
            else "#147a3d"
            if "完成" in text
            else "#1f2937"
        )
        self.log_text.SetDefaultStyle(
            wx.TextAttr(wx.Colour(foreground), wx.Colour("#f7f9fb"))
        )
        self.log_text.AppendText(text + "\n")
        if self.log_text.GetNumberOfLines() > 4000:
            self.log_text.Remove(0, self.log_text.GetLineEnd(500))
        self.log_text.ShowPosition(self.log_text.GetLastPosition())

    def _pump_events(self, _event=None) -> None:
        try:
            while True:
                event_data = self.events.get_nowait()
                kind = event_data[0]
                if kind == "log":
                    self._append_log(event_data[1])
                elif kind == "status":
                    self._handle_status(
                        event_data[1],
                        event_data[2],
                        event_data[3],
                    )
                elif kind == "result":
                    self.results[event_data[1]] = event_data[2]
                elif kind == "duration":
                    self._handle_duration(
                        event_data[1],
                        event_data[2],
                        event_data[3],
                    )
                elif kind == "batch_done":
                    self._handle_done(event_data[1], event_data[2])
                elif kind == "mining_log":
                    self._append_log(event_data[1])
                elif kind == "mining_done":
                    self._handle_mining_done(
                        event_data[1],
                        event_data[2],
                    )
        except queue.Empty:
            pass

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(0, int(round(seconds)))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, remaining_seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"
        return f"{minutes:02d}:{remaining_seconds:02d}"

    def _duration_worker(self) -> None:
        ffmpeg: Path | None = None
        while True:
            row_id, source = self.duration_requests.get()
            try:
                if ffmpeg is None:
                    ffmpeg = find_ffmpeg(self.root_dir)
                seconds = probe_media_duration(ffmpeg, source)
                text = (
                    self._format_duration(seconds)
                    if seconds is not None
                    else "--:--"
                )
            except Exception:
                text = "--:--"
            self.events.put(("duration", row_id, source, text))

    def _handle_duration(self, row_id: int, source: Path, text: str) -> None:
        index = self.row_index.get(row_id)
        if index is None or index >= len(self.rows):
            return
        if self.rows[index].source == source:
            self.rows[index].duration = text
            self.list_ctrl.SetItem(index, 2, text)

    def _on_close(self, event) -> None:
        if self.running or self.mining:
            wx.MessageBox(
                "任务正在执行，请等待完成后再关闭。",
                APP_TITLE,
                wx.ICON_WARNING,
            )
            event.Veto()
            return
        self.timer.Stop()
        self.Destroy()


def _configured_headless_config(args, root: Path) -> BatchConfig:
    config = load_batch_config(root, Path(args.config) if args.config else None)
    if args.model_path:
        config.model_path = Path(args.model_path)
    if args.tokens_path:
        config.tokens_path = Path(args.tokens_path)
    if args.vad_model:
        config.vad_model_path = Path(args.vad_model)
    if args.error_log:
        config.error_log_path = Path(args.error_log)
    if args.workers is not None:
        config.workers = args.workers
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.vad_threshold is not None:
        config.vad_threshold = args.vad_threshold
    if args.vad_max_speech is not None:
        config.vad_max_speech_duration = args.vad_max_speech
    if args.hard_max_speech is not None:
        config.hard_max_speech_duration = args.hard_max_speech
    if args.language is not None:
        config.language = args.language
    if args.dynaudnorm is not None:
        config.dynaudnorm = args.dynaudnorm
    if args.postprocess_rules is not None:
        config.postprocess_rules_path = Path(args.postprocess_rules)
    if args.force is not None:
        config.force = args.force
    if args.max_retries is not None:
        config.max_retries = args.max_retries
    return config.normalize()


def run_headless(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--force", action="store_true", default=None)
    parser.add_argument("--workers", type=int, choices=(1, 2))
    parser.add_argument(
        "--batch-size",
        type=int,
        choices=range(4, 17),
        default=None,
    )
    parser.add_argument("--model-path")
    parser.add_argument("--tokens-path")
    parser.add_argument("--vad-model")
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--vad-max-speech",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--hard-max-speech",
        type=float,
        default=None,
        help="应用层硬上限秒数；0 表示关闭。",
    )
    parser.add_argument(
        "--language",
        help="zh、auto、en、ja、ko 或 yue。",
    )
    parser.add_argument(
        "--dynaudnorm",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--postprocess-rules")
    parser.add_argument("--error-log")
    parser.add_argument("--config")
    parser.add_argument("--metrics-json")
    parser.add_argument("--max-retries", type=int)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args(argv)

    root = resource_root()
    config = _configured_headless_config(args, root)
    input_paths = [Path(value).resolve() for value in args.files]
    results: dict[int, BatchItemResult] = {}

    def log(message: str) -> None:
        if sys.stdout is not None:
            try:
                print(message, flush=True)
            except OSError:
                pass

    processor = ExclusiveBatchProcessor(
        root=root,
        config=config,
        cancel_event=threading.Event(),
        log_callback=log,
        status_callback=lambda row_id, state, stage: log(
            f"[{row_id + 1}] {state}: {stage}"
        ),
        result_callback=lambda row_id, result: results.__setitem__(
            row_id,
            result,
        ),
    )
    result_map = processor.run(list(enumerate(input_paths)))
    for index in range(len(input_paths)):
        if index in result_map:
            item = result_map[index]
            log(
                f"[RESULT] {item.source.name}: {item.state}, "
                f"cues={item.cue_count}, elapsed={item.elapsed:.2f}s, "
                f"ASR={item.asr_seconds:.2f}s, RTF={item.rtf:.2f}x"
            )

    if args.metrics_json:
        metrics_path = Path(args.metrics_json).expanduser().resolve()
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics = {
            "workers": config.workers,
            "num_threads": config.num_threads,
            "ffmpeg_threads": config.ffmpeg_threads,
            "batch_size": config.batch_size,
            "vad_threshold": config.vad_threshold,
            "vad_max_speech_duration": config.vad_max_speech_duration,
            "hard_max_speech_duration": config.hard_max_speech_duration,
            "language": config.language,
            "dynaudnorm": config.dynaudnorm,
            "postprocess_rules_path": (
                str(config.postprocess_rules_path)
                if config.postprocess_rules_path is not None
                else None
            ),
            "results": {
                str(index): {
                    "source": str(item.source),
                    "srt": str(item.srt) if item.srt else None,
                    "state": item.state,
                    "cue_count": item.cue_count,
                    "duration": item.duration,
                    "elapsed": item.elapsed,
                    "asr_seconds": item.asr_seconds,
                    "rtf": item.rtf,
                    "asr_rtf": item.asr_rtf,
                    "error": item.error,
                }
                for index, item in result_map.items()
            },
        }
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return (
        0
        if result_map
        and all(
            item.state in {"完成", "已跳过"}
            for item in result_map.values()
        )
        else 1
    )


def main() -> int:
    if "--headless" in sys.argv[1:]:
        return run_headless(sys.argv[1:])

    app = wx.App(False)
    frame = BatchFrame()
    frame.Show()
    app.MainLoop()
    return 0


