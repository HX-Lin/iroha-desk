from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from ..charts import (
    AblationBarWidget,
    HeatmapWidget,
    LatentScatterWidget,
    MultiLineChartWidget,
    draw_marker_shape,
)
from ..icons import make_icon
from ..theme import KV_COLORS, MODALITY_COLORS, MODALITY_LABELS, MODALITY_SHAPES, apply_card_shadow


def _make_marker_icon(mod: str) -> QtGui.QIcon:
    pix = QtGui.QPixmap(16, 16)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    draw_marker_shape(p, MODALITY_SHAPES.get(mod, "circle"), 8.0, 8.0, 4.6, QtGui.QColor(MODALITY_COLORS.get(mod, "#94A3B8")))
    p.end()
    return QtGui.QIcon(pix)


class ProbePage(QtWidgets.QWidget):
    """Interactive Multimodal Latent Space Probe workbench."""

    version_changed = QtCore.Signal(str)
    rerun_probe_requested = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._probe: dict[str, Any] = {}
        self._hidden: set[str] = set()
        self._chips: dict[str, QtWidgets.QPushButton] = {}

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        container = QtWidgets.QWidget()
        scroll.setWidget(container)
        root = QtWidgets.QVBoxLayout(container)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        # Control bar
        ctrl_card = QtWidgets.QFrame()
        ctrl_card.setObjectName("Card")
        apply_card_shadow(ctrl_card)
        c_lay = QtWidgets.QVBoxLayout(ctrl_card)
        c_lay.setContentsMargins(14, 12, 14, 12)
        c_lay.setSpacing(10)

        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(8)
        self.cb_version = QtWidgets.QComboBox()
        self.cb_version.addItem("V5 Closed-Loop (7 模态 · 40 KV)", "v5")
        self.cb_version.addItem("V4 Multimodal (5 模态 · 30 KV)", "v4")
        self.cb_version.currentIndexChanged.connect(lambda: self.version_changed.emit(self.current_version()))

        self.cb_proj = QtWidgets.QComboBox()
        self.cb_proj.addItem("联合 2D PCA", "projection_pca")
        self.cb_proj.addItem("L2 归一化余弦 PCA", "projection_cosine_pca")
        self.cb_proj.currentIndexChanged.connect(self._render_all)

        self.cb_matrix = QtWidgets.QComboBox()
        self.cb_matrix.addItem("Linear CKA (结构对齐)", "cka_matrix")
        self.cb_matrix.addItem("Paired Cosine (方向对齐)", "cosine_matrix")
        self.cb_matrix.currentIndexChanged.connect(self._render_all)

        self.cb_regime = QtWidgets.QComboBox()
        self.cb_regime.addItem("Visual + Tactile Keytar", "obs_keytar")
        self.cb_regime.addItem("Audio Speech", "audio_speech")
        self.cb_regime.currentIndexChanged.connect(self._render_all)

        self.cb_step = QtWidgets.QComboBox()
        self.cb_step.addItem("4 步 ODE 平均", "avg")
        for s in range(4):
            self.cb_step.addItem(f"ODE Step {s}", str(s))
        self.cb_step.currentIndexChanged.connect(self._render_all)

        btn_rerun = QtWidgets.QPushButton("重新跑真实探针")
        btn_rerun.setObjectName("PrimaryBtn")
        btn_rerun.setIcon(make_icon("sparkles", "#032211", 15))
        btn_rerun.clicked.connect(lambda: self.rerun_probe_requested.emit(self.current_version()))

        for lbl_txt, widget in [
            ("模型:", self.cb_version),
            ("投影:", self.cb_proj),
            ("矩阵:", self.cb_matrix),
            ("场景:", self.cb_regime),
        ]:
            l_w = QtWidgets.QLabel(lbl_txt)
            l_w.setObjectName("MutedLabel")
            row1.addWidget(l_w)
            row1.addWidget(widget)
        row1.addWidget(self.cb_step)
        row1.addStretch()
        row1.addWidget(btn_rerun)
        c_lay.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        self.chips_layout = QtWidgets.QHBoxLayout()
        self.chips_layout.setSpacing(6)
        self.lbl_meta = QtWidgets.QLabel("加载中...")
        self.lbl_meta.setObjectName("MonoMuted")
        row2.addLayout(self.chips_layout)
        row2.addStretch()
        row2.addWidget(self.lbl_meta)
        c_lay.addLayout(row2)
        root.addWidget(ctrl_card)

        # Row 1 charts: Scatter + CKA Heatmap
        g1 = QtWidgets.QHBoxLayout()
        g1.setSpacing(12)

        sc_card = QtWidgets.QFrame()
        sc_card.setObjectName("Card")
        apply_card_shadow(sc_card)
        sc_lay = QtWidgets.QVBoxLayout(sc_card)
        sc_lay.setContentsMargins(14, 12, 14, 12)
        sc_lay.setSpacing(8)
        sc_t = QtWidgets.QLabel("多模态潜空间 2D 分布")
        sc_t.setObjectName("SectionTitle")
        self.scatter = LatentScatterWidget()
        self.scatter.setMinimumHeight(340)
        sc_lay.addWidget(sc_t)
        sc_lay.addWidget(self.scatter, 1)

        hm_card = QtWidgets.QFrame()
        hm_card.setObjectName("Card")
        apply_card_shadow(hm_card)
        hm_lay = QtWidgets.QVBoxLayout(hm_card)
        hm_lay.setContentsMargins(14, 12, 14, 12)
        hm_lay.setSpacing(8)
        hm_t = QtWidgets.QLabel("7×7 跨模态对齐热力图 (CKA / Paired Cosine)")
        hm_t.setObjectName("SectionTitle")
        self.cka_heatmap = HeatmapWidget()
        self.cka_heatmap.setMinimumHeight(340)
        hm_lay.addWidget(hm_t)
        hm_lay.addWidget(self.cka_heatmap, 1)

        g1.addWidget(sc_card, 1)
        g1.addWidget(hm_card, 1)
        root.addLayout(g1)

        # Row 2 charts: 6x7 Layer Cross-Attention + 4-step ODE evolution
        g2 = QtWidgets.QHBoxLayout()
        g2.setSpacing(12)

        at_card = QtWidgets.QFrame()
        at_card.setObjectName("Card")
        apply_card_shadow(at_card)
        at_lay = QtWidgets.QVBoxLayout(at_card)
        at_lay.setContentsMargins(14, 12, 14, 12)
        at_lay.setSpacing(8)
        at_t = QtWidgets.QLabel("6 层 Flow Block × KV 源交叉注意力融合")
        at_t.setObjectName("SectionTitle")
        self.attn_heatmap = HeatmapWidget()
        self.attn_heatmap.setMinimumHeight(300)
        at_lay.addWidget(at_t)
        at_lay.addWidget(self.attn_heatmap, 1)

        st_card = QtWidgets.QFrame()
        st_card.setObjectName("Card")
        apply_card_shadow(st_card)
        st_lay = QtWidgets.QVBoxLayout(st_card)
        st_lay.setContentsMargins(14, 12, 14, 12)
        st_lay.setSpacing(8)
        st_hdr = QtWidgets.QHBoxLayout()
        st_t = QtWidgets.QLabel("4 步 Rectified Flow ODE 注意力演化")
        st_t.setObjectName("SectionTitle")
        self.lbl_gates = QtWidgets.QLabel("")
        self.lbl_gates.setObjectName("MonoMuted")
        st_hdr.addWidget(st_t)
        st_hdr.addStretch()
        st_hdr.addWidget(self.lbl_gates)
        self.step_chart = MultiLineChartWidget()
        self.step_chart.setMinimumHeight(300)
        st_lay.addLayout(st_hdr)
        st_lay.addWidget(self.step_chart, 1)

        g2.addWidget(at_card, 1)
        g2.addWidget(st_card, 1)
        root.addLayout(g2)

        # Row 3 charts: Ablation + Spectra + Linear Probe Table
        g3 = QtWidgets.QHBoxLayout()
        g3.setSpacing(12)

        ab_card = QtWidgets.QFrame()
        ab_card.setObjectName("Card")
        apply_card_shadow(ab_card)
        ab_lay = QtWidgets.QVBoxLayout(ab_card)
        ab_lay.setContentsMargins(14, 12, 14, 12)
        ab_lay.setSpacing(8)
        ab_t = QtWidgets.QLabel("模态消融敏感度 (ODE L2 位移 / ΔMSE)")
        ab_t.setObjectName("SectionTitle")
        self.ablation_bars = AblationBarWidget()
        self.ablation_bars.setMinimumHeight(250)
        ab_lay.addWidget(ab_t)
        ab_lay.addWidget(self.ablation_bars, 1)

        sp_card = QtWidgets.QFrame()
        sp_card.setObjectName("Card")
        apply_card_shadow(sp_card)
        sp_lay = QtWidgets.QVBoxLayout(sp_card)
        sp_lay.setContentsMargins(14, 12, 14, 12)
        sp_lay.setSpacing(8)
        sp_t = QtWidgets.QLabel("奇异值谱与有效秩 (eRank)")
        sp_t.setObjectName("SectionTitle")
        self.spectra_chart = MultiLineChartWidget()
        self.spectra_chart.setMinimumHeight(220)
        self.lbl_erank = QtWidgets.QLabel("")
        self.lbl_erank.setObjectName("MonoMuted")
        self.lbl_erank.setWordWrap(True)
        sp_lay.addWidget(sp_t)
        sp_lay.addWidget(self.spectra_chart, 1)
        sp_lay.addWidget(self.lbl_erank)

        lp_card = QtWidgets.QFrame()
        lp_card.setObjectName("Card")
        apply_card_shadow(lp_card)
        lp_lay = QtWidgets.QVBoxLayout(lp_card)
        lp_lay.setContentsMargins(14, 12, 14, 12)
        lp_lay.setSpacing(8)
        lp_t = QtWidgets.QLabel("冻结潜空间线性探针读出")
        lp_t.setObjectName("SectionTitle")
        self.linear_table = QtWidgets.QTableWidget(0, 2)
        self.linear_table.setHorizontalHeaderLabels(["探针任务 / 模态", "实测指标"])
        self.linear_table.verticalHeader().setVisible(False)
        self.linear_table.setAlternatingRowColors(True)
        self.linear_table.setShowGrid(False)
        self.linear_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.linear_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        lp_lay.addWidget(lp_t)
        lp_lay.addWidget(self.linear_table, 1)

        g3.addWidget(ab_card, 1)
        g3.addWidget(sp_card, 1)
        g3.addWidget(lp_card, 1)
        root.addLayout(g3)

    def current_version(self) -> str:
        return str(self.cb_version.currentData() or "v5")

    def update_probe(self, probe: dict[str, Any]) -> None:
        self._probe = probe
        self._hidden.clear()
        self._rebuild_chips(probe.get("modalities") or [])
        self.lbl_meta.setText(
            f"ep {probe.get('epoch', 0)} · val_flow={probe.get('val_flow_loss', 0)} · "
            f"N={probe.get('num_samples', 0)} (obs={probe.get('obs_samples', 0)}, audio={probe.get('audio_samples', 0)})"
        )
        gates = probe.get("gates") or {}
        g_str = f"audio_gate={gates.get('audio_gate', '-')}"
        if "obs_gate" in gates:
            g_str += f" · obs_gate={gates.get('obs_gate')}"
        self.lbl_gates.setText(g_str)
        self._render_all()

    def _rebuild_chips(self, mods: list[str]) -> None:
        while self.chips_layout.count():
            it = self.chips_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self._chips.clear()
        for m in mods:
            btn = QtWidgets.QPushButton(MODALITY_LABELS.get(m, m))
            btn.setObjectName("ChipBtn")
            btn.setCheckable(True)
            btn.setChecked(True)
            btn.setIcon(_make_marker_icon(m))
            btn.toggled.connect(lambda checked, mod=m: self._on_chip_toggled(mod, checked))
            self.chips_layout.addWidget(btn)
            self._chips[m] = btn

    def _on_chip_toggled(self, mod: str, checked: bool) -> None:
        if checked:
            self._hidden.discard(mod)
        else:
            self._hidden.add(mod)
        self._render_scatter()
        self._render_spectra()

    def _render_all(self) -> None:
        if not self._probe:
            return
        self._render_scatter()
        self._render_cka()
        self._render_attention()
        self._render_ablation()
        self._render_spectra()
        self._render_linear_table()

    def _render_scatter(self) -> None:
        proj_key = str(self.cb_proj.currentData() or "projection_pca")
        proj = self._probe.get(proj_key) or {}
        self.scatter.set_data(proj.get("points") or [], proj.get("explained_var") or [0.0, 0.0], self._hidden)

    def _render_cka(self) -> None:
        mods = self._probe.get("modalities") or []
        labels = [MODALITY_LABELS.get(m, m) for m in mods]
        m_key = str(self.cb_matrix.currentData() or "cka_matrix")
        align = self._probe.get("alignment") or {}
        mat = align.get(m_key) or []
        ov = align.get("overlap_matrix") or []
        mode = "cosine" if m_key == "cosine_matrix" else "cka"
        self.cka_heatmap.set_data(labels, labels, mat, mode=mode, extra=ov)

    def _render_attention(self) -> None:
        attn_map = self._probe.get("attention") or {}
        reg_key = str(self.cb_regime.currentData() or "obs_keytar")
        reg = attn_map.get(reg_key) or (next(iter(attn_map.values())) if attn_map else None)
        kvs = self._probe.get("kv_sources") or []
        if not reg:
            self.attn_heatmap.set_data([], [], [])
            self.step_chart.set_data([], [])
            return

        step_sel = str(self.cb_step.currentData() or "avg")
        if step_sel == "avg":
            mat = reg.get("layer_x_kv") or []
        else:
            all_steps = reg.get("layer_step_kv") or []
            s_idx = int(step_sel)
            mat = all_steps[s_idx] if s_idx < len(all_steps) else (reg.get("layer_x_kv") or [])
        row_labels = [f"Layer {i}" for i in range(len(mat))]
        self.attn_heatmap.set_data(row_labels, kvs, mat, mode="attn")

        s_mat = reg.get("step_x_kv") or []
        series = []
        for k, kv_name in enumerate(kvs):
            series.append(
                {
                    "name": kv_name,
                    "color": KV_COLORS[k % len(KV_COLORS)],
                    "values": [float(row[k]) for row in s_mat if k < len(row)],
                }
            )
        self.step_chart.set_data(series, x_labels=[f"Step {i}" for i in range(len(s_mat))])

    def _render_ablation(self) -> None:
        ab = self._probe.get("ablation") or {}
        reg_key = str(self.cb_regime.currentData() or "obs_keytar")
        rows = ab.get(reg_key) or (next(iter(ab.values())) if ab else [])
        self.ablation_bars.set_data(rows)

    def _render_spectra(self) -> None:
        specs = self._probe.get("spectra") or {}
        mods = [m for m in (self._probe.get("modalities") or []) if m not in self._hidden and m in specs]
        series = []
        erank_parts = []
        for m in mods:
            sv = (specs[m].get("singular_values") or [])[:24]
            series.append({"name": MODALITY_LABELS.get(m, m).split()[0], "color": MODALITY_COLORS.get(m, "#94A3B8"), "values": sv})
            erank_parts.append(f"{MODALITY_LABELS.get(m, m).split()[0]}={specs[m].get('erank', 0)}")
        self.spectra_chart.set_data(series, x_labels=[f"σ{i+1}" for i in range(24)])
        self.lbl_erank.setText("eRank: " + " · ".join(erank_parts))

    def _render_linear_table(self) -> None:
        lp = self._probe.get("linear_probes") or {}
        rows: list[tuple[str, str, bool]] = []
        for m, r in (lp.get("emotion_acc") or {}).items():
            rows.append((f"Emotion ← {m}", f"Acc {r.get('acc', 0)*100:.1f}% (n={r.get('n', 0)})", False))
        for m, r in (lp.get("strap_s_param") or {}).items():
            r2 = float(r.get("r2", 0))
            rows.append((f"Strap s ← {m}", f"R²={r2:.4f} · MAE={r.get('mae', 0)}", r2 >= 0.85))
        for m, r in (lp.get("clearance") or {}).items():
            r2 = float(r.get("r2", 0))
            rows.append((f"Clearance ← {m}", f"R²={r2:.4f} · MAE={r.get('mae', 0)}", r2 >= 0.85))
        if lp.get("aux_geo_head"):
            ag = lp["aux_geo_head"]
            rows.append(("aux_geo_head (V5)", f"s MAE={ag.get('s_param_mae')} · clr={ag.get('clearance_mae')}", True))
        self.linear_table.setRowCount(len(rows))
        for i, (k, v, hi) in enumerate(rows):
            self.linear_table.setRowHeight(i, 30)
            self.linear_table.setItem(i, 0, QtWidgets.QTableWidgetItem(k))
            val_item = QtWidgets.QTableWidgetItem(v)
            if hi:
                val_item.setForeground(QtGui.QColor("#22C55E"))
            self.linear_table.setItem(i, 1, val_item)
