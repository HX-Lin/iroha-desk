from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from ..charts import MultiLineChartWidget
from ..icons import make_icon
from ..theme import apply_card_shadow


class JepaPage(QtWidgets.QWidget):
    """Motion-JEPA V1-V5 evolution strip, loss curves, benchmark scorecard, and V5 launcher."""

    start_train_requested = QtCore.Signal(str, dict)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._jepa_data: dict[str, Any] = {}

        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        container = QtWidgets.QWidget()
        scroll.setWidget(container)
        root = QtWidgets.QVBoxLayout(container)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        # 5-column horizontal V1 -> V5 evolution strip
        self.evo_row = QtWidgets.QHBoxLayout()
        self.evo_row.setSpacing(10)
        root.addLayout(self.evo_row)

        # Middle: Loss Curve + V5 Training Launch
        mid_row = QtWidgets.QHBoxLayout()
        mid_row.setSpacing(12)

        curve_card = QtWidgets.QFrame()
        curve_card.setObjectName("Card")
        apply_card_shadow(curve_card)
        c_lay = QtWidgets.QVBoxLayout(curve_card)
        c_lay.setContentsMargins(14, 12, 14, 12)
        c_hdr = QtWidgets.QHBoxLayout()
        c_title = QtWidgets.QLabel("训练 Flow Loss 曲线")
        c_title.setObjectName("SectionTitle")
        self.cb_curve = QtWidgets.QComboBox()
        self.cb_curve.addItems(["v4_multimodal", "v5_closed_loop"])
        self.cb_curve.currentIndexChanged.connect(self._render_curve)
        c_hdr.addWidget(c_title)
        c_hdr.addStretch()
        c_hdr.addWidget(self.cb_curve)
        c_lay.addLayout(c_hdr)
        self.loss_chart = MultiLineChartWidget()
        c_lay.addWidget(self.loss_chart, 1)

        train_card = QtWidgets.QFrame()
        train_card.setObjectName("Card")
        apply_card_shadow(train_card)
        t_lay = QtWidgets.QVBoxLayout(train_card)
        t_lay.setContentsMargins(16, 14, 16, 14)
        t_lay.setSpacing(12)
        t_hdr = QtWidgets.QHBoxLayout()
        t_title = QtWidgets.QLabel("V5 闭环训练参数与启动")
        t_title.setObjectName("SectionTitle")
        t_pill = QtWidgets.QLabel("Dual-RGB + 16D Tactile")
        t_pill.setObjectName("PillInfo")
        t_hdr.addWidget(t_title)
        t_hdr.addStretch()
        t_hdr.addWidget(t_pill)
        t_lay.addLayout(t_hdr)

        form = QtWidgets.QFormLayout()
        form.setSpacing(10)
        self.sp_epochs = QtWidgets.QSpinBox()
        self.sp_epochs.setRange(1, 100)
        self.sp_epochs.setValue(24)
        self.sp_bs = QtWidgets.QSpinBox()
        self.sp_bs.setRange(8, 128)
        self.sp_bs.setValue(64)
        self.ed_lr = QtWidgets.QLineEdit("3.5e-4")
        form.addRow("Epochs:", self.sp_epochs)
        form.addRow("Batch Size:", self.sp_bs)
        form.addRow("Learning Rate:", self.ed_lr)
        t_lay.addLayout(form)

        self.lbl_v5_data = QtWidgets.QLabel("V5 观测数据统计加载中...")
        self.lbl_v5_data.setObjectName("MutedLabel")
        self.lbl_v5_data.setWordWrap(True)
        t_lay.addWidget(self.lbl_v5_data)

        btn_start = QtWidgets.QPushButton("启动 Motion-JEPA V5 闭环训练")
        btn_start.setObjectName("PrimaryBtn")
        btn_start.setIcon(make_icon("sparkles", "#032211", 15))
        btn_start.clicked.connect(
            lambda: self.start_train_requested.emit(
                "jepa_v5_train",
                {
                    "epochs": self.sp_epochs.value(),
                    "batch_size": self.sp_bs.value(),
                    "lr": float(self.ed_lr.text().strip() or "3.5e-4"),
                },
            )
        )
        t_lay.addWidget(btn_start)
        t_lay.addStretch()

        mid_row.addWidget(curve_card, 6)
        mid_row.addWidget(train_card, 4)
        root.addLayout(mid_row)

        # Bottom: Benchmark Scorecard Table
        bench_card = QtWidgets.QFrame()
        bench_card.setObjectName("Card")
        apply_card_shadow(bench_card)
        b_lay = QtWidgets.QVBoxLayout(bench_card)
        b_lay.setContentsMargins(14, 12, 14, 12)
        b_lay.setSpacing(8)
        b_title = QtWidgets.QLabel("跨版本 Benchmark 评测对比 (benchmark_report.json)")
        b_title.setObjectName("SectionTitle")
        b_lay.addWidget(b_title)

        self.bench_table = QtWidgets.QTableWidget(0, 8)
        self.bench_table.setHorizontalHeaderLabels(
            ["模型版本", "综合得分", "平滑度(30)", "连续性(15)", "解剖(20)", "音频响应°", "推理耗时", "门控状态"]
        )
        self.bench_table.verticalHeader().setVisible(False)
        self.bench_table.setAlternatingRowColors(True)
        self.bench_table.setShowGrid(False)
        self.bench_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.bench_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.bench_table.setMinimumHeight(155)
        b_lay.addWidget(self.bench_table)
        root.addWidget(bench_card)

    def update_jepa(self, data: dict[str, Any]) -> None:
        self._jepa_data = data
        while self.evo_row.count():
            item = self.evo_row.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        versions = data.get("versions") or []
        accents = ["#64748B", "#38BDF8", "#A78BFA", "#F59E0B", "#22C55E"]
        for idx, v in enumerate(versions):
            card = QtWidgets.QFrame()
            card.setObjectName("Card")
            if idx == len(versions) - 1:
                card.setStyleSheet("QFrame#Card { background-color: #152038; border: 1px solid #22C55E; border-radius: 12px; }")
            apply_card_shadow(card)
            lay = QtWidgets.QVBoxLayout(card)
            lay.setContentsMargins(12, 10, 12, 10)
            lay.setSpacing(6)

            top = QtWidgets.QHBoxLayout()
            ver_badge = QtWidgets.QLabel(f"V{idx + 1}")
            ver_badge.setStyleSheet(
                f"background-color: {accents[idx % len(accents)]}; color: #090D16; "
                "border-radius: 6px; padding: 1px 7px; font-weight: 700; font-size: 11px;"
            )
            sz_pill = QtWidgets.QLabel(f"{v.get('ckpt_size_mb', 0):.1f} MB" if v.get("ckpt_exists") else "未训练")
            sz_pill.setObjectName("PillOk" if v.get("ckpt_exists") else "PillWarn")
            top.addWidget(ver_badge)
            top.addStretch()
            top.addWidget(sz_pill)
            lay.addLayout(top)

            raw_title = str(v.get("title", "")).split("·")[-1].strip()
            t = QtWidgets.QLabel(raw_title)
            t.setObjectName("SectionTitle")
            t.setWordWrap(True)
            dims = QtWidgets.QLabel(str(v.get("dims", "")))
            dims.setObjectName("MonoMuted")
            dims.setWordWrap(True)
            notes = QtWidgets.QLabel(str(v.get("notes", "")))
            notes.setObjectName("MutedLabel")
            notes.setWordWrap(True)
            lay.addWidget(t)
            lay.addWidget(dims)
            lay.addWidget(notes)
            lay.addStretch()

            onnx = v.get("onnx_files") or []
            if onnx or v.get("probe_available"):
                tag = QtWidgets.QLabel(("ONNX ✓  " if onnx else "") + ("探针就绪" if v.get("probe_available") else ""))
                tag.setObjectName("PillInfo")
                tag.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
                lay.addWidget(tag)
            self.evo_row.addWidget(card, 1)

        dm = data.get("v5_data_meta")
        if isinstance(dm, list):
            self.lbl_v5_data.setText(f"V5 观测集: {len(dm)} 条双视角 RGB + 触觉轨迹 (128×128, tactile=16D)")
        elif isinstance(dm, dict) and dm.get("num_episodes"):
            self.lbl_v5_data.setText(
                f"V5 观测集: {dm.get('num_episodes')} 条双视角 RGB + 触觉轨迹 "
                f"({dm.get('img_size', 128)}×{dm.get('img_size', 128)}, tactile={dm.get('tactile_dim', 16)}D)"
            )

        bench = data.get("benchmark")
        if isinstance(bench, list):
            self.bench_table.setRowCount(len(bench))
            for i, item in enumerate(bench):
                self.bench_table.setRowHeight(i, 34)
                sc = item.get("scorecard") or {}
                dims = sc.get("dimensions") or {}
                m = item.get("metrics") or {}
                passed = bool(sc.get("all_gates_passed"))
                vals = [
                    str(item.get("name", "-")),
                    f"{sc.get('overall_score', 0):.1f}",
                    f"{dims.get('smoothness_30', 0):.1f}",
                    f"{dims.get('continuity_15', 0):.1f}",
                    f"{dims.get('anatomy_20', 0):.1f}",
                    f"{m.get('audio_delta_deg', 0):.2f}°",
                    f"{m.get('gen_latency_ms', 0):.1f} ms",
                    "PASS" if passed else "CHECK",
                ]
                for c_idx, txt in enumerate(vals):
                    cell = QtWidgets.QTableWidgetItem(txt)
                    if c_idx > 0:
                        cell.setTextAlignment(QtCore.Qt.AlignCenter)
                    if c_idx == 7:
                        cell.setForeground(QtGui.QColor("#22C55E" if passed else "#F59E0B"))
                    self.bench_table.setItem(i, c_idx, cell)
        self._render_curve()

    def _render_curve(self) -> None:
        vid = self.cb_curve.currentText()
        ver = next((v for v in (self._jepa_data.get("versions") or []) if v.get("id") == vid), None)
        rows = (ver or {}).get("metrics") or []
        if not rows:
            self.loss_chart.set_data([], [])
            return
        x_labels = [f"ep {r.get('epoch', i + 1)}" for i, r in enumerate(rows)]
        tr = [float(r.get("train_flow") if r.get("train_flow") is not None else r.get("flow_loss", 0.0)) for r in rows]
        va = [float(r.get("val_flow") if r.get("val_flow") is not None else r.get("val_flow_loss", 0.0)) for r in rows]
        self.loss_chart.set_data(
            [
                {"name": "Train Flow", "color": "#38BDF8", "values": tr},
                {"name": "Val Flow", "color": "#22C55E", "values": va},
            ],
            x_labels=x_labels,
        )
