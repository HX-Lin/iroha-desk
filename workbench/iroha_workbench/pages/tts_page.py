from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from ..charts import WaveformWidget
from ..client import AsyncWorker, AudioPlayer, StudioClient
from ..icons import make_icon
from ..theme import apply_card_shadow


class PackItemWidget(QtWidgets.QWidget):
    """Rich custom list card for a TTS character pack with circular monogram avatar."""

    def __init__(self, pack: dict[str, Any], parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(10)

        pid = str(pack.get("pack_id", "?"))
        lang = str(pack.get("language", "ja")).upper()
        colors = {"JA": "#22C55E", "ZH": "#F472B6", "EN": "#38BDF8"}
        col = colors.get(lang, "#A78BFA")

        avatar = QtWidgets.QLabel(pid[:2].upper())
        avatar.setFixedSize(36, 36)
        avatar.setAlignment(QtCore.Qt.AlignCenter)
        avatar.setStyleSheet(
            f"background-color: rgba(255,255,255,0.06); color: {col}; "
            f"border: 1.5px solid {col}; border-radius: 18px; font-weight: 700; font-size: 12px;"
        )
        lay.addWidget(avatar)

        mid = QtWidgets.QVBoxLayout()
        mid.setSpacing(2)
        name = QtWidgets.QLabel(str(pack.get("display_name") or pid))
        name.setStyleSheet("font-weight: 600; font-size: 13px; color: #F8FAFC;")
        sz = f"{pack.get('model_size_mb', 0):.1f} MB" if pack.get("model_exists") else "参考/待训练"
        meta = QtWidgets.QLabel(f"{lang} · {pack.get('backend')} · {sz}")
        meta.setObjectName("MutedLabel")
        mid.addWidget(name)
        mid.addWidget(meta)
        lay.addLayout(mid, 1)

        if pack.get("active"):
            badge = QtWidgets.QLabel("默认")
            badge.setObjectName("PillOk")
            badge.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
            lay.addWidget(badge)


class NewPackDialog(QtWidgets.QDialog):
    """Native modal dialog for creating a new TTS character pack."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("新建 TTS 角色包")
        self.setMinimumWidth(480)
        lay = QtWidgets.QFormLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        self.ed_id = QtWidgets.QLineEdit()
        self.ed_id.setPlaceholderText("例如: bocchi_ja")
        self.ed_name = QtWidgets.QLineEdit()
        self.ed_name.setPlaceholderText("例如: 后藤一里 (Bocchi)")
        self.cb_backend = QtWidgets.QComboBox()
        self.cb_backend.addItems(["piper_plus", "kokoro", "gpt_sovits_v2pro"])
        self.cb_lang = QtWidgets.QComboBox()
        self.cb_lang.addItems(["ja", "zh", "en"])

        ds_row = QtWidgets.QHBoxLayout()
        self.ed_ds = QtWidgets.QLineEdit()
        self.ed_ds.setPlaceholderText("包含 metadata.csv 与 wavs/ 的目录")
        btn_pick = QtWidgets.QPushButton("浏览...")
        btn_pick.clicked.connect(self._pick_dir)
        ds_row.addWidget(self.ed_ds, 1)
        ds_row.addWidget(btn_pick)

        self.ed_sample = QtWidgets.QLineEdit("あの、今日もよろしくお願いします。")

        lay.addRow("Pack ID:", self.ed_id)
        lay.addRow("显示名称:", self.ed_name)
        lay.addRow("推理后端:", self.cb_backend)
        lay.addRow("语言:", self.cb_lang)
        lay.addRow("数据集目录:", ds_row)
        lay.addRow("默认试听文本:", self.ed_sample)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addRow(btns)

    def _pick_dir(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "选择角色数据集目录")
        if d:
            self.ed_ds.setText(d)

    def payload(self) -> dict[str, Any]:
        return {
            "pack_id": self.ed_id.text().strip(),
            "display_name": self.ed_name.text().strip(),
            "backend": self.cb_backend.currentText(),
            "language": self.cb_lang.currentText(),
            "dataset_dir": self.ed_ds.text().strip(),
            "sample_text": self.ed_sample.text().strip(),
        }


class TTSPage(QtWidgets.QWidget):
    """Multi-character TTS pack manager, live audition with waveform, dataset inspector, and trainer."""

    status_message = QtCore.Signal(str)
    start_train_requested = QtCore.Signal(str, dict)
    packs_changed = QtCore.Signal()

    def __init__(self, client: StudioClient, audio: AudioPlayer, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.client = client
        self.audio = audio
        self._workers: list[AsyncWorker] = []
        self._packs: list[dict[str, Any]] = []
        self._selected: dict[str, Any] | None = None
        self._dataset_dir: Path | None = None

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        # Left column: character packs list
        left_card = QtWidgets.QFrame()
        left_card.setObjectName("Card")
        apply_card_shadow(left_card)
        left_card.setMinimumWidth(300)
        left_card.setMaximumWidth(350)
        l_lay = QtWidgets.QVBoxLayout(left_card)
        l_lay.setContentsMargins(14, 14, 14, 14)
        l_lay.setSpacing(10)

        l_top = QtWidgets.QHBoxLayout()
        l_title = QtWidgets.QLabel("TTS 角色包")
        l_title.setObjectName("SectionTitle")
        btn_new = QtWidgets.QPushButton("新建角色")
        btn_new.setObjectName("PrimaryBtn")
        btn_new.setIcon(make_icon("plus", "#032211", 14))
        btn_new.clicked.connect(self._create_pack_dialog)
        l_top.addWidget(l_title)
        l_top.addStretch()
        l_top.addWidget(btn_new)
        l_lay.addLayout(l_top)

        self.pack_list = QtWidgets.QListWidget()
        self.pack_list.setSpacing(4)
        self.pack_list.currentRowChanged.connect(self._on_pack_selected)
        l_lay.addWidget(self.pack_list, 1)

        l_actions = QtWidgets.QHBoxLayout()
        self.btn_activate = QtWidgets.QPushButton("设为默认声线")
        self.btn_activate.setIcon(make_icon("check", "#CBD5E1", 14))
        self.btn_activate.clicked.connect(self._activate_pack)
        self.btn_delete = QtWidgets.QPushButton("删除")
        self.btn_delete.setObjectName("DangerBtn")
        self.btn_delete.setIcon(make_icon("trash", "#FCA5A5", 14))
        self.btn_delete.clicked.connect(self._delete_pack)
        l_actions.addWidget(self.btn_activate, 1)
        l_actions.addWidget(self.btn_delete)
        l_lay.addLayout(l_actions)

        root.addWidget(left_card)

        # Right column: top audition + waveform, bottom dataset + train
        right_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)

        top_card = QtWidgets.QFrame()
        top_card.setObjectName("Card")
        apply_card_shadow(top_card)
        t_lay = QtWidgets.QVBoxLayout(top_card)
        t_lay.setContentsMargins(16, 14, 16, 14)
        t_lay.setSpacing(10)

        t_hdr = QtWidgets.QHBoxLayout()
        self.lbl_pack_title = QtWidgets.QLabel("选择左侧角色包")
        self.lbl_pack_title.setObjectName("TitleLabel")
        self.lbl_pack_sub = QtWidgets.QLabel("")
        self.lbl_pack_sub.setObjectName("MutedLabel")
        self.lbl_pack_badge = QtWidgets.QLabel("当前默认")
        self.lbl_pack_badge.setObjectName("PillOk")
        self.lbl_pack_badge.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.lbl_pack_badge.setVisible(False)
        t_hdr.addWidget(self.lbl_pack_title)
        t_hdr.addSpacing(8)
        t_hdr.addWidget(self.lbl_pack_sub)
        t_hdr.addStretch()
        t_hdr.addWidget(self.lbl_pack_badge)
        t_lay.addLayout(t_hdr)

        sliders_grid = QtWidgets.QGridLayout()
        sliders_grid.setHorizontalSpacing(18)
        sliders_grid.setVerticalSpacing(8)
        self._sliders: dict[str, tuple[QtWidgets.QSlider, QtWidgets.QLabel, float]] = {}
        specs = [
            ("length_scale", "语速 (length_scale)", 70, 150, 100, 0.01),
            ("noise_scale", "音色随机 (noise_scale)", 5, 80, 22, 0.01),
            ("noise_w", "韵律方差 (noise_w)", 5, 90, 35, 0.01),
            ("volume", "输出音量 (volume)", 20, 120, 85, 0.01),
        ]
        for idx, (key, label, lo, hi, default, scale) in enumerate(specs):
            r, c = divmod(idx, 2)
            box = QtWidgets.QVBoxLayout()
            box.setSpacing(4)
            row_lbl = QtWidgets.QHBoxLayout()
            l_name = QtWidgets.QLabel(label)
            l_name.setObjectName("MutedLabel")
            l_val = QtWidgets.QLabel(f"{default * scale:.2f}")
            l_val.setObjectName("MonoMuted")
            row_lbl.addWidget(l_name)
            row_lbl.addStretch()
            row_lbl.addWidget(l_val)
            sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(default)
            sl.valueChanged.connect(lambda v, lv=l_val, sc=scale: lv.setText(f"{v * sc:.2f}"))
            box.addLayout(row_lbl)
            box.addWidget(sl)
            sliders_grid.addLayout(box, r, c)
            self._sliders[key] = (sl, l_val, scale)
        t_lay.addLayout(sliders_grid)

        aud_row = QtWidgets.QHBoxLayout()
        self.ed_text = QtWidgets.QLineEdit()
        self.ed_text.setPlaceholderText("输入试听台词...")
        self.cb_emotion = QtWidgets.QComboBox()
        self.cb_emotion.addItems(["neutral", "happy", "sad", "angry", "surprised"])
        self.btn_preview = QtWidgets.QPushButton("生成并试听")
        self.btn_preview.setObjectName("PrimaryBtn")
        self.btn_preview.setIcon(make_icon("play", "#032211", 14))
        self.btn_preview.clicked.connect(self._preview_tts)
        self.btn_save = QtWidgets.QPushButton("保存参数")
        self.btn_save.clicked.connect(self._save_params)
        aud_row.addWidget(self.ed_text, 1)
        aud_row.addWidget(self.cb_emotion)
        aud_row.addWidget(self.btn_preview)
        aud_row.addWidget(self.btn_save)
        t_lay.addLayout(aud_row)

        self.waveform = WaveformWidget()
        t_lay.addWidget(self.waveform)

        bot_card = QtWidgets.QFrame()
        bot_card.setObjectName("Card")
        apply_card_shadow(bot_card)
        b_lay = QtWidgets.QVBoxLayout(bot_card)
        b_lay.setContentsMargins(16, 14, 16, 14)
        b_lay.setSpacing(10)

        b_hdr = QtWidgets.QHBoxLayout()
        b_title = QtWidgets.QLabel("数据集抽检与微调导出")
        b_title.setObjectName("SectionTitle")
        b_hint = QtWidgets.QLabel("双击样本行可直接播放原始 WAV")
        b_hint.setObjectName("MutedLabel")
        self.lbl_ds_info = QtWidgets.QLabel("--")
        self.lbl_ds_info.setObjectName("PillInfo")
        b_hdr.addWidget(b_title)
        b_hdr.addSpacing(8)
        b_hdr.addWidget(b_hint)
        b_hdr.addStretch()
        b_hdr.addWidget(self.lbl_ds_info)
        b_lay.addLayout(b_hdr)

        train_row = QtWidgets.QHBoxLayout()
        self.sp_epochs = QtWidgets.QSpinBox()
        self.sp_epochs.setRange(1, 1000)
        self.sp_epochs.setValue(40)
        self.sp_bs = QtWidgets.QSpinBox()
        self.sp_bs.setRange(1, 64)
        self.sp_bs.setValue(16)
        self.ed_lr = QtWidgets.QLineEdit("1e-4")
        self.ed_lr.setMaximumWidth(86)
        btn_train = QtWidgets.QPushButton("启动 Piper-Plus 微调导出")
        btn_train.setObjectName("PrimaryBtn")
        btn_train.clicked.connect(lambda: self._emit_train(False))
        btn_dry = QtWidgets.QPushButton("Dry-Run 校验")
        btn_dry.clicked.connect(lambda: self._emit_train(True))

        train_row.addWidget(QtWidgets.QLabel("Epochs:"))
        train_row.addWidget(self.sp_epochs)
        train_row.addWidget(QtWidgets.QLabel("Batch:"))
        train_row.addWidget(self.sp_bs)
        train_row.addWidget(QtWidgets.QLabel("LR:"))
        train_row.addWidget(self.ed_lr)
        train_row.addStretch()
        train_row.addWidget(btn_dry)
        train_row.addWidget(btn_train)
        b_lay.addLayout(train_row)

        self.ds_table = QtWidgets.QTableWidget(0, 3)
        self.ds_table.setHorizontalHeaderLabels(["样本 ID", "文本转写", "时长 (s)"])
        self.ds_table.verticalHeader().setVisible(False)
        self.ds_table.setAlternatingRowColors(True)
        self.ds_table.setShowGrid(False)
        self.ds_table.setColumnWidth(0, 150)
        self.ds_table.setColumnWidth(2, 85)
        self.ds_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.ds_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.ds_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.ds_table.cellDoubleClicked.connect(self._play_dataset_row)
        b_lay.addWidget(self.ds_table, 1)

        right_split.addWidget(top_card)
        right_split.addWidget(bot_card)
        right_split.setStretchFactor(0, 4)
        right_split.setStretchFactor(1, 6)
        root.addWidget(right_split, 1)

    def update_packs(self, data: dict[str, Any]) -> None:
        self._packs = data.get("packs") or []
        prev_id = self._selected.get("pack_id") if self._selected else None
        self.pack_list.blockSignals(True)
        self.pack_list.clear()
        sel_row = 0
        for idx, p in enumerate(self._packs):
            item = QtWidgets.QListWidgetItem()
            widget = PackItemWidget(p)
            item.setSizeHint(QtCore.QSize(0, 62))
            self.pack_list.addItem(item)
            self.pack_list.setItemWidget(item, widget)
            if prev_id and p.get("pack_id") == prev_id:
                sel_row = idx
            elif not prev_id and p.get("active"):
                sel_row = idx
        self.pack_list.blockSignals(False)
        if self._packs:
            self.pack_list.setCurrentRow(sel_row)
            self._on_pack_selected(sel_row)

    def _on_pack_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._packs):
            return
        p = self._packs[row]
        self._selected = p
        self.lbl_pack_title.setText(str(p.get("display_name") or p.get("pack_id")))
        self.lbl_pack_sub.setText(str(p.get("subtitle") or ""))
        self.lbl_pack_badge.setVisible(bool(p.get("active")))
        self.btn_delete.setEnabled(not bool(p.get("builtin")))
        pr = p.get("params") or {}
        for key, (sl, lv, sc) in self._sliders.items():
            val = float(pr.get(key, sl.value() * sc))
            sl.setValue(int(round(val / sc)))
            lv.setText(f"{val:.2f}")
        self.ed_text.setText(str(p.get("sample_text") or ""))
        td = p.get("train_defaults") or {}
        self.sp_epochs.setValue(int(td.get("epochs", 40)))
        self.sp_bs.setValue(int(td.get("batch_size", 16)))

        pid = str(p.get("pack_id"))
        w = AsyncWorker(lambda: self.client.get_pack_dataset(pid), self)
        w.finished_ok.connect(self._on_dataset_loaded)
        w.failed.connect(lambda _: self.lbl_ds_info.setText("数据集暂不可用"))
        self._workers.append(w)
        w.start()

    def _on_dataset_loaded(self, ds: dict[str, Any]) -> None:
        if not ds.get("exists"):
            self.lbl_ds_info.setText("未配置数据集目录")
            self.ds_table.setRowCount(0)
            self._dataset_dir = None
            return
        self._dataset_dir = Path(str(ds.get("dataset_dir", "")))
        self.lbl_ds_info.setText(f"{ds.get('num_wavs', 0)} WAV · 约 {ds.get('total_duration_sec', 0)}s")
        samples = ds.get("samples") or []
        self.ds_table.setRowCount(len(samples))
        for i, s in enumerate(samples):
            self.ds_table.setRowHeight(i, 32)
            self.ds_table.setItem(i, 0, QtWidgets.QTableWidgetItem(str(s.get("id", ""))))
            self.ds_table.setItem(i, 1, QtWidgets.QTableWidgetItem(str(s.get("text", ""))))
            dur_item = QtWidgets.QTableWidgetItem(f"{s.get('duration_sec', 0):.2f} s")
            dur_item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.ds_table.setItem(i, 2, dur_item)

    def _play_dataset_row(self, row: int, _col: int) -> None:
        if not self._dataset_dir:
            return
        item = self.ds_table.item(row, 0)
        if not item:
            return
        utt_id = item.text().strip()
        fname = utt_id if utt_id.lower().endswith(".wav") else f"{utt_id}.wav"
        cand = self._dataset_dir / "wavs" / fname
        if not cand.exists():
            cand = self._dataset_dir / fname
        if cand.exists():
            try:
                self.waveform.load_wav(cand, f"数据集样本: {cand.name}")
                player = self.audio.play(cand)
                self.status_message.emit(f"正在通过 {player} 播放样本: {cand.name}")
            except Exception as exc:
                self.status_message.emit(f"播放失败: {exc}")

    def _current_params(self) -> dict[str, float]:
        return {k: round(sl.value() * sc, 2) for k, (sl, _, sc) in self._sliders.items()}

    def _save_params(self) -> None:
        if not self._selected:
            return
        pid = str(self._selected["pack_id"])
        patch = {"params": self._current_params(), "sample_text": self.ed_text.text().strip()}
        w = AsyncWorker(lambda: self.client.update_pack(pid, patch), self)
        w.finished_ok.connect(lambda _: (self.status_message.emit(f"已保存 {pid} 参数"), self.packs_changed.emit()))
        w.failed.connect(lambda e: self.status_message.emit(f"保存失败: {e}"))
        self._workers.append(w)
        w.start()

    def _activate_pack(self) -> None:
        if not self._selected:
            return
        pid = str(self._selected["pack_id"])
        w = AsyncWorker(lambda: self.client.activate_pack(pid), self)
        w.finished_ok.connect(lambda _: (self.status_message.emit(f"已切换默认角色包: {pid}"), self.packs_changed.emit()))
        w.failed.connect(lambda e: self.status_message.emit(f"切换失败: {e}"))
        self._workers.append(w)
        w.start()

    def _delete_pack(self) -> None:
        if not self._selected or self._selected.get("builtin"):
            return
        pid = str(self._selected["pack_id"])
        w = AsyncWorker(lambda: self.client.delete_pack(pid), self)
        w.finished_ok.connect(lambda _: (self.status_message.emit(f"已删除角色包: {pid}"), self.packs_changed.emit()))
        w.failed.connect(lambda e: self.status_message.emit(f"删除失败: {e}"))
        self._workers.append(w)
        w.start()

    def _create_pack_dialog(self) -> None:
        dlg = NewPackDialog(self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            payload = dlg.payload()
            w = AsyncWorker(lambda: self.client.create_pack(payload), self)
            w.finished_ok.connect(lambda _: (self.status_message.emit("已创建角色包"), self.packs_changed.emit()))
            w.failed.connect(lambda e: self.status_message.emit(f"创建失败: {e}"))
            self._workers.append(w)
            w.start()

    def _preview_tts(self) -> None:
        if not self._selected:
            return
        pid = str(self._selected["pack_id"])
        txt = self.ed_text.text().strip()
        emo = self.cb_emotion.currentText()
        pr = self._current_params()
        self.btn_preview.setEnabled(False)
        w = AsyncWorker(lambda: self.client.preview_pack_wav(pid, txt, emo, pr), self)
        w.finished_ok.connect(self._on_preview_ready)
        w.failed.connect(lambda e: (self.btn_preview.setEnabled(True), self.status_message.emit(f"试听失败: {e}")))
        self._workers.append(w)
        w.start()

    def _on_preview_ready(self, wav_path: Path) -> None:
        self.btn_preview.setEnabled(True)
        try:
            self.waveform.load_wav(wav_path, f"实时合成试听: {wav_path.name}")
            cmd = self.audio.play(wav_path)
            self.status_message.emit(f"正在通过 {cmd} 播放合成试听")
        except Exception as exc:
            self.status_message.emit(f"播放失败: {exc}")

    def _emit_train(self, dry_run: bool) -> None:
        if not self._selected:
            return
        self.start_train_requested.emit(
            "tts_train",
            {
                "pack_id": self._selected["pack_id"],
                "epochs": self.sp_epochs.value(),
                "batch_size": self.sp_bs.value(),
                "base_lr": self.ed_lr.text().strip() or "1e-4",
                "dry_run": dry_run,
            },
        )
