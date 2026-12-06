from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .client import AsyncWorker, AudioPlayer, StudioClient
from .icons import make_brand_logo, make_icon
from .pages.jepa_page import JepaPage
from .pages.overview_page import OverviewPage
from .pages.probe_page import ProbePage
from .pages.tts_page import TTSPage


class IrohaWorkbenchWindow(QtWidgets.QMainWindow):
    """Native PySide6 desktop workbench for Iroha TTS & Motion-JEPA."""

    def __init__(self, client: StudioClient | None = None, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.client = client or StudioClient()
        self.audio = AudioPlayer()
        self._workers: list[AsyncWorker] = []

        self.setWindowTitle("Iroha Studio · 训练配置与潜空间探针工作台")
        self.resize(1480, 940)

        central = QtWidgets.QWidget()
        central.setObjectName("CentralCanvas")
        self.setCentralWidget(central)
        outer = QtWidgets.QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Left navigation rail
        nav = QtWidgets.QFrame()
        nav.setObjectName("NavRail")
        nav.setFixedWidth(226)
        n_lay = QtWidgets.QVBoxLayout(nav)
        n_lay.setContentsMargins(14, 18, 14, 16)
        n_lay.setSpacing(6)

        brand_row = QtWidgets.QHBoxLayout()
        brand_row.setSpacing(10)
        logo_lbl = QtWidgets.QLabel()
        logo_lbl.setPixmap(make_brand_logo(36))
        logo_lbl.setFixedSize(36, 36)
        brand_txt = QtWidgets.QVBoxLayout()
        brand_txt.setSpacing(1)
        brand = QtWidgets.QLabel("Iroha Studio")
        brand.setObjectName("TitleLabel")
        sub = QtWidgets.QLabel("Desktop ML Workbench")
        sub.setObjectName("MutedLabel")
        brand_txt.addWidget(brand)
        brand_txt.addWidget(sub)
        brand_row.addWidget(logo_lbl)
        brand_row.addLayout(brand_txt)
        n_lay.addLayout(brand_row)
        n_lay.addSpacing(18)

        nav_hdr = QtWidgets.QLabel("工作区")
        nav_hdr.setObjectName("MutedLabel")
        n_lay.addWidget(nav_hdr)
        n_lay.addSpacing(2)

        self._nav_group = QtWidgets.QButtonGroup(self)
        self._nav_group.setExclusive(True)
        nav_specs = [
            ("总览与任务台", "overview", 0),
            ("TTS 角色包", "voice", 1),
            ("Motion-JEPA V1-V5", "jepa", 2),
            ("潜空间探针", "probe", 3),
        ]
        self.nav_buttons: list[QtWidgets.QPushButton] = []
        for label, icon_name, idx in nav_specs:
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("NavBtn")
            btn.setIcon(make_icon(icon_name, "#CBD5E1", 17))
            btn.setIconSize(QtCore.QSize(17, 17))
            btn.setCheckable(True)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda _=False, i=idx: self.switch_page(i))
            self._nav_group.addButton(btn, idx)
            n_lay.addWidget(btn)
            self.nav_buttons.append(btn)

        n_lay.addStretch()

        # Bottom daemon connection card
        conn_card = QtWidgets.QFrame()
        conn_card.setObjectName("SubCard")
        c_lay = QtWidgets.QVBoxLayout(conn_card)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(6)
        self.lbl_conn = QtWidgets.QLabel("检测守护进程...")
        self.lbl_conn.setObjectName("PillWarn")
        self.lbl_conn_sub = QtWidgets.QLabel("127.0.0.1:9090")
        self.lbl_conn_sub.setObjectName("MonoMuted")
        c_lay.addWidget(self.lbl_conn)
        c_lay.addWidget(self.lbl_conn_sub)
        n_lay.addWidget(conn_card)

        outer.addWidget(nav)

        # Right main area: TopBar + Stacked pages
        right_col = QtWidgets.QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        topbar = QtWidgets.QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(54)
        t_lay = QtWidgets.QHBoxLayout(topbar)
        t_lay.setContentsMargins(20, 8, 20, 8)
        t_lay.setSpacing(12)

        self.lbl_top_title = QtWidgets.QLabel("总览与任务台")
        self.lbl_top_title.setObjectName("TitleLabel")
        self.lbl_top_pack = QtWidgets.QLabel("Voice: iroha")
        self.lbl_top_pack.setObjectName("PillInfo")
        self.lbl_top_motion = QtWidgets.QLabel("JEPA: v5_closed_loop")
        self.lbl_top_motion.setObjectName("PillViolet")
        btn_refresh = QtWidgets.QPushButton("刷新数据")
        btn_refresh.setIcon(make_icon("refresh", "#E2E8F0", 15))
        btn_refresh.clicked.connect(self.refresh_all)

        t_lay.addWidget(self.lbl_top_title)
        t_lay.addSpacing(8)
        t_lay.addWidget(self.lbl_top_pack)
        t_lay.addWidget(self.lbl_top_motion)
        t_lay.addStretch()
        t_lay.addWidget(btn_refresh)
        right_col.addWidget(topbar)

        self.stack = QtWidgets.QStackedWidget()
        self.overview_page = OverviewPage(self.client)
        self.tts_page = TTSPage(self.client, self.audio)
        self.jepa_page = JepaPage()
        self.probe_page = ProbePage()

        self.stack.addWidget(self.overview_page)
        self.stack.addWidget(self.tts_page)
        self.stack.addWidget(self.jepa_page)
        self.stack.addWidget(self.probe_page)
        right_col.addWidget(self.stack, 1)

        outer.addLayout(right_col, 1)

        # Signals
        self.overview_page.status_message.connect(self._show_status)
        self.overview_page.probe_finished.connect(self.refresh_probe)
        self.tts_page.status_message.connect(self._show_status)
        self.tts_page.packs_changed.connect(self.refresh_all)
        self.tts_page.start_train_requested.connect(self._launch_from_child)
        self.jepa_page.start_train_requested.connect(self._launch_from_child)
        self.probe_page.version_changed.connect(lambda v: self.refresh_probe(v))
        self.probe_page.rerun_probe_requested.connect(lambda v: self._launch_from_child("jepa_probe", {"version": v}))

        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(2500)
        self._poll_timer.timeout.connect(self.overview_page.poll_selected_job)
        self._poll_timer.start()

        self.refresh_all()

    def switch_page(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if 0 <= idx < len(self.nav_buttons):
            self.nav_buttons[idx].setChecked(True)
            self.lbl_top_title.setText(self.nav_buttons[idx].text())

    def _show_status(self, msg: str) -> None:
        self.statusBar().showMessage(msg, 5000)

    def _launch_from_child(self, job_type: str, params: dict) -> None:
        self.switch_page(0)
        self.overview_page.start_job(job_type, params)

    def refresh_all(self) -> None:
        self.refresh_overview()
        self.refresh_packs()
        self.refresh_jepa()
        self.refresh_probe(self.probe_page.current_version())

    def refresh_overview(self) -> None:
        w = AsyncWorker(self.client.get_overview, self)
        w.finished_ok.connect(self._on_overview)
        self._workers.append(w)
        w.start()

    def _on_overview(self, ov: dict) -> None:
        online = bool(ov.get("_online"))
        self.lbl_conn.setText("Daemon 9090 在线" if online else "离线只读模式")
        self.lbl_conn.setObjectName("PillOk" if online else "PillWarn")
        self.lbl_conn.style().unpolish(self.lbl_conn)
        self.lbl_conn.style().polish(self.lbl_conn)
        self.lbl_top_pack.setText(f"Voice: {ov.get('active_pack_id', 'iroha')}")
        self.lbl_top_motion.setText(f"JEPA: {ov.get('motion_version', 'v5_closed_loop')}")
        self.overview_page.update_overview(ov)

    def refresh_packs(self) -> None:
        w = AsyncWorker(self.client.list_packs, self)
        w.finished_ok.connect(self.tts_page.update_packs)
        self._workers.append(w)
        w.start()

    def refresh_jepa(self) -> None:
        w = AsyncWorker(self.client.get_jepa_overview, self)
        w.finished_ok.connect(self.jepa_page.update_jepa)
        self._workers.append(w)
        w.start()

    def refresh_probe(self, version: str | None = None) -> None:
        ver = version or self.probe_page.current_version()
        w = AsyncWorker(lambda: self.client.get_latent_probe(ver), self)
        w.finished_ok.connect(self.probe_page.update_probe)
        w.failed.connect(lambda e: self._show_status(f"加载 {ver} 探针失败: {e}"))
        self._workers.append(w)
        w.start()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.audio.stop()
        super().closeEvent(event)
