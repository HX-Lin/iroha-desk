from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtWidgets

from ..charts import RingGaugeWidget
from ..client import AsyncWorker, StudioClient
from ..icons import make_icon
from ..theme import apply_card_shadow


class OverviewPage(QtWidgets.QWidget):
    """Hardware Ring-Gauge KPIs, multimodal pipeline strip, job launcher, and streaming terminal."""

    status_message = QtCore.Signal(str)
    probe_finished = QtCore.Signal()

    def __init__(self, client: StudioClient, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.client = client
        self._workers: list[AsyncWorker] = []
        self._selected_job_id: str | None = None
        self._active_pack_id = "iroha"
        self._jobs: list[dict[str, Any]] = []

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        # Top 4 Ring-Gauge KPI Cards
        kpi_row = QtWidgets.QHBoxLayout()
        kpi_row.setSpacing(12)
        self._kpis: list[dict[str, Any]] = []
        kpi_specs = [
            ("GPU 与显存", "#22C55E"),
            ("内存与 CPU", "#38BDF8"),
            ("当前 TTS 声线", "#A78BFA"),
            ("磁盘与 JEPA 模型", "#F59E0B"),
        ]
        for title, accent in kpi_specs:
            card = QtWidgets.QFrame()
            card.setObjectName("Card")
            apply_card_shadow(card)
            h = QtWidgets.QHBoxLayout(card)
            h.setContentsMargins(14, 12, 14, 12)
            h.setSpacing(12)

            gauge = RingGaugeWidget(accent=accent)
            txt_col = QtWidgets.QVBoxLayout()
            txt_col.setSpacing(3)
            lbl_t = QtWidgets.QLabel(title)
            lbl_t.setObjectName("MutedLabel")
            val = QtWidgets.QLabel("--")
            val.setObjectName("StatValue")
            sub = QtWidgets.QLabel("--")
            sub.setObjectName("MutedLabel")
            sub.setWordWrap(True)
            txt_col.addWidget(lbl_t)
            txt_col.addWidget(val)
            txt_col.addWidget(sub)
            h.addWidget(gauge)
            h.addLayout(txt_col, 1)
            kpi_row.addWidget(card, 1)
            self._kpis.append({"gauge": gauge, "val": val, "sub": sub, "accent": accent})
        root.addLayout(kpi_row)

        # Multimodal Closed-Loop Pipeline Strip
        pipe_card = QtWidgets.QFrame()
        pipe_card.setObjectName("Card")
        p_lay = QtWidgets.QHBoxLayout(pipe_card)
        p_lay.setContentsMargins(14, 10, 14, 10)
        p_lay.setSpacing(10)
        p_title = QtWidgets.QLabel("实时闭环推理链路")
        p_title.setObjectName("SectionTitle")
        p_lay.addWidget(p_title)
        p_lay.addSpacing(8)
        for text, pill_id in [
            ("TTS Character Pack", "PillInfo"),
            ("→", "MutedLabel"),
            ("Audio Prosody (16D)", "PillInfo"),
            ("→", "MutedLabel"),
            ("Motion-JEPA V5 (Dual-RGB + 16D Tactile)", "PillOk"),
            ("→", "MutedLabel"),
            ("3D Avatar (Wayland)", "PillViolet"),
        ]:
            lbl = QtWidgets.QLabel(text)
            lbl.setObjectName(pill_id)
            p_lay.addWidget(lbl)
        p_lay.addStretch()
        root.addWidget(pipe_card)

        # Main split: Left launcher + history, Right live terminal
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        left_card = QtWidgets.QFrame()
        left_card.setObjectName("Card")
        apply_card_shadow(left_card)
        l_lay = QtWidgets.QVBoxLayout(left_card)
        l_lay.setContentsMargins(14, 14, 14, 14)
        l_lay.setSpacing(10)

        hdr_row = QtWidgets.QHBoxLayout()
        hdr = QtWidgets.QLabel("快捷训练与探针任务")
        hdr.setObjectName("SectionTitle")
        badge = QtWidgets.QLabel("单卡串行保护")
        badge.setObjectName("PillInfo")
        hdr_row.addWidget(hdr)
        hdr_row.addStretch()
        hdr_row.addWidget(badge)
        l_lay.addLayout(hdr_row)

        btn_v5 = QtWidgets.QPushButton("重新采样 V5 潜空间探针 (真实 Checkpoint)")
        btn_v5.setObjectName("PrimaryBtn")
        btn_v5.setIcon(make_icon("sparkles", "#032211", 16))
        btn_v5.clicked.connect(lambda: self.start_job("jepa_probe", {"version": "v5"}))

        btn_v4 = QtWidgets.QPushButton("重新采样 V4 潜空间探针")
        btn_v4.setIcon(make_icon("probe", "#CBD5E1", 16))
        btn_v4.clicked.connect(lambda: self.start_job("jepa_probe", {"version": "v4"}))

        btn_dry = QtWidgets.QPushButton("验证当前角色包 TTS 训练脚本 (--dry-run)")
        btn_dry.setIcon(make_icon("check", "#CBD5E1", 16))
        btn_dry.clicked.connect(lambda: self.start_job("tts_train", {"pack_id": self._active_pack_id, "dry_run": True}))

        l_lay.addWidget(btn_v5)
        l_lay.addWidget(btn_v4)
        l_lay.addWidget(btn_dry)
        l_lay.addSpacing(4)

        hist_lbl = QtWidgets.QLabel("任务队列与历史记录")
        hist_lbl.setObjectName("SectionTitle")
        l_lay.addWidget(hist_lbl)

        self.jobs_table = QtWidgets.QTableWidget(0, 3)
        self.jobs_table.setHorizontalHeaderLabels(["任务名称", "状态", "Job ID"])
        self.jobs_table.verticalHeader().setVisible(False)
        self.jobs_table.setAlternatingRowColors(True)
        self.jobs_table.setShowGrid(False)
        self.jobs_table.horizontalHeader().setStretchLastSection(True)
        self.jobs_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.jobs_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.jobs_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.jobs_table.itemSelectionChanged.connect(self._on_job_selected)
        l_lay.addWidget(self.jobs_table, 1)

        right_card = QtWidgets.QFrame()
        right_card.setObjectName("Card")
        apply_card_shadow(right_card)
        r_lay = QtWidgets.QVBoxLayout(right_card)
        r_lay.setContentsMargins(14, 14, 14, 14)
        r_lay.setSpacing(10)

        r_top = QtWidgets.QHBoxLayout()
        r_title = QtWidgets.QLabel("实时终端输出 (stdout / stderr)")
        r_title.setObjectName("SectionTitle")
        self.lbl_job_status = QtWidgets.QLabel("IDLE")
        self.lbl_job_status.setObjectName("PillInfo")
        btn_clear = QtWidgets.QPushButton("清空")
        btn_clear.clicked.connect(lambda: self.log_box.clear())
        self.btn_stop = QtWidgets.QPushButton("停止任务")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.setIcon(make_icon("stop", "#FCA5A5", 14))
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_selected_job)

        r_top.addWidget(r_title)
        r_top.addSpacing(8)
        r_top.addWidget(self.lbl_job_status)
        r_top.addStretch()
        r_top.addWidget(btn_clear)
        r_top.addWidget(self.btn_stop)
        r_lay.addLayout(r_top)

        self.log_box = QtWidgets.QPlainTextEdit()
        self.log_box.setObjectName("LogBox")
        self.log_box.setReadOnly(True)
        self.log_box.setPlainText("等待任务启动。点击左侧快捷按钮，或在 TTS / Motion-JEPA 页面发起训练。")
        r_lay.addWidget(self.log_box, 1)

        split.addWidget(left_card)
        split.addWidget(right_card)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 7)
        root.addWidget(split, 1)

    def update_overview(self, ov: dict[str, Any]) -> None:
        hw = ov.get("hardware") or {}
        gpu = hw.get("gpu")
        if gpu:
            mem_used = float(gpu.get("mem_used_mb", 0))
            mem_tot = max(1.0, float(gpu.get("mem_total_mb", 1)))
            vram_pct = 100.0 * mem_used / mem_tot
            self._kpis[0]["val"].setText(f"{gpu.get('util_pct', 0):.0f}% · {gpu.get('temp_c', 0):.0f}°C")
            self._kpis[0]["sub"].setText(f"{gpu.get('name', 'GPU')}\nVRAM {mem_used/1024:.1f} / {mem_tot/1024:.1f} GB")
            self._kpis[0]["gauge"].set_value(vram_pct, f"{vram_pct:.0f}%")
        else:
            self._kpis[0]["val"].setText("CPU 模式")
            self._kpis[0]["sub"].setText("未检测到 nvidia-smi")
            self._kpis[0]["gauge"].set_value(0, "CPU")

        ram_u = float(hw.get("ram_used_gb", 0))
        ram_t = max(0.1, float(hw.get("ram_total_gb", 1)))
        ram_pct = 100.0 * ram_u / ram_t
        self._kpis[1]["val"].setText(f"{ram_u:.1f} / {ram_t:.0f} GB")
        self._kpis[1]["sub"].setText(f"{hw.get('cpu_cores', 1)} 逻辑核心 · 系统内存")
        self._kpis[1]["gauge"].set_value(ram_pct, f"{ram_pct:.0f}%")

        self._active_pack_id = str(ov.get("active_pack_id") or "iroha")
        self._kpis[2]["val"].setText(self._active_pack_id)
        self._kpis[2]["sub"].setText(f"{ov.get('tts_backend', '-')}\nmode: {ov.get('tts_voice_mode', '-')}")
        self._kpis[2]["gauge"].set_value(100 if ov.get("_online") else 30, "ON" if ov.get("_online") else "OFF")

        df = float(hw.get("disk_free_gb", 0))
        dt = max(0.1, float(hw.get("disk_total_gb", 1)))
        used_pct = 100.0 * (dt - df) / dt
        self._kpis[3]["val"].setText(f"{df:.1f} GB 可用")
        self._kpis[3]["sub"].setText(f"总计 {dt:.0f} GB · {ov.get('motion_version', 'v5')}")
        self._kpis[3]["gauge"].set_value(used_pct, f"{used_pct:.0f}%")

        jobs = ov.get("jobs") or []
        self._jobs = jobs
        self.jobs_table.setRowCount(len(jobs))
        running_id = None
        for idx, j in enumerate(jobs):
            self.jobs_table.setRowHeight(idx, 32)
            self.jobs_table.setItem(idx, 0, QtWidgets.QTableWidgetItem(str(j.get("title", ""))))
            self.jobs_table.setItem(idx, 1, QtWidgets.QTableWidgetItem(str(j.get("status", ""))))
            self.jobs_table.setItem(idx, 2, QtWidgets.QTableWidgetItem(str(j.get("job_id", ""))))
            if j.get("status") == "running":
                running_id = j.get("job_id")

        if running_id:
            self._selected_job_id = running_id
        elif not self._selected_job_id and jobs:
            self._selected_job_id = jobs[0].get("job_id")
        self.btn_stop.setEnabled(running_id is not None)
        if self._selected_job_id:
            self.poll_selected_job()

    def _on_job_selected(self) -> None:
        rows = self.jobs_table.selectionModel().selectedRows()
        if rows:
            idx = rows[0].row()
            if idx < len(self._jobs):
                self._selected_job_id = self._jobs[idx].get("job_id")
                self.poll_selected_job()

    def start_job(self, job_type: str, params: dict[str, Any]) -> None:
        w = AsyncWorker(lambda: self.client.start_job(job_type, params), self)
        w.finished_ok.connect(self._on_job_started)
        w.failed.connect(lambda err: self.status_message.emit(f"启动任务失败: {err}"))
        self._workers.append(w)
        w.start()

    def _on_job_started(self, res: dict[str, Any]) -> None:
        job = res.get("job") or {}
        self._selected_job_id = job.get("job_id")
        self.btn_stop.setEnabled(True)
        self.status_message.emit(f"已启动任务: {job.get('title', '')}")
        self.poll_selected_job()

    def poll_selected_job(self) -> None:
        if not self._selected_job_id:
            return
        jid = self._selected_job_id
        w = AsyncWorker(lambda: self.client.get_job(jid), self)
        w.finished_ok.connect(self._on_job_polled)
        self._workers.append(w)
        w.start()

    def _on_job_polled(self, job: dict[str, Any]) -> None:
        tail = job.get("log_tail") or []
        self.log_box.setPlainText("\n".join(tail) if tail else "(等待输出...)")
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())
        st = str(job.get("status", "idle")).upper()
        self.lbl_job_status.setText(st)
        is_run = st == "RUNNING"
        self.btn_stop.setEnabled(is_run)
        if not is_run and job.get("job_type") == "jepa_probe" and job.get("status") == "succeeded":
            self.probe_finished.emit()

    def _stop_selected_job(self) -> None:
        if not self._selected_job_id:
            return
        jid = self._selected_job_id
        w = AsyncWorker(lambda: self.client.stop_job(jid), self)
        w.finished_ok.connect(lambda _: self.status_message.emit("已发送停止信号"))
        self._workers.append(w)
        w.start()
