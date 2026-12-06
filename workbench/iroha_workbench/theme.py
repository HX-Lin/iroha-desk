from __future__ import annotations

from PySide6 import QtGui, QtWidgets

MODALITY_COLORS: dict[str, str] = {
    "motion_ctx": "#38BDF8",
    "motion_fut": "#22C55E",
    "audio": "#F59E0B",
    "text_intent": "#A78BFA",
    "visual_rgb": "#F472B6",
    "tactile": "#FB7185",
    "fused_pred": "#FACC15",
}

MODALITY_LABELS: dict[str, str] = {
    "motion_ctx": "Motion Ctx",
    "motion_fut": "Motion Fut",
    "audio": "Audio",
    "text_intent": "Text Intent",
    "visual_rgb": "Visual RGB",
    "tactile": "Tactile",
    "fused_pred": "Fused Pred",
}

MODALITY_SHAPES: dict[str, str] = {
    "motion_ctx": "circle",
    "motion_fut": "diamond",
    "audio": "triangle",
    "text_intent": "square",
    "visual_rgb": "hex",
    "tactile": "cross",
    "fused_pred": "star",
}

KV_COLORS: list[str] = [
    "#A78BFA",
    "#94A3B8",
    "#2DD4BF",
    "#F59E0B",
    "#38BDF8",
    "#F472B6",
    "#FB7185",
]

UI_FONT_FAMILY = "Noto Sans CJK SC"
MONO_FONT_FAMILY = "JetBrains Maple Mono"

STUDIO_QSS = """
QMainWindow, QDialog, QWidget#CentralCanvas {
    background-color: #090D16;
    color: #F1F5F9;
    font-family: "Noto Sans CJK SC", "Noto Sans CJK JP", sans-serif;
    font-size: 13px;
}
QWidget {
    color: #F1F5F9;
    font-family: "Noto Sans CJK SC", "Noto Sans CJK JP", sans-serif;
    font-size: 13px;
}
QLabel {
    background: transparent;
    border: none;
}
QFrame#Card {
    background-color: #131B2E;
    border: 1px solid #22304A;
    border-radius: 12px;
}
QFrame#SubCard {
    background-color: #0F1627;
    border: 1px solid #1E293B;
    border-radius: 10px;
}
QFrame#NavRail {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0E1526, stop:1 #090E1A);
    border-right: 1px solid #1E293B;
}
QFrame#TopBar {
    background-color: #0C1220;
    border-bottom: 1px solid #1E293B;
}
QStatusBar {
    background-color: #090D16;
    border-top: 1px solid #1E293B;
    color: #94A3B8;
    font-size: 12px;
}
QLabel#TitleLabel {
    font-size: 16px;
    font-weight: 700;
    color: #F8FAFC;
}
QLabel#SectionTitle {
    font-size: 13.5px;
    font-weight: 600;
    color: #F8FAFC;
}
QLabel#MutedLabel {
    color: #94A3B8;
    font-size: 12px;
}
QLabel#MonoMuted {
    font-family: "JetBrains Maple Mono", monospace;
    color: #94A3B8;
    font-size: 11.5px;
}
QLabel#StatValue {
    font-family: "JetBrains Maple Mono", monospace;
    font-size: 20px;
    font-weight: 700;
    color: #F8FAFC;
}
QLabel#PillOk {
    background-color: rgba(34, 197, 94, 0.14);
    color: #86EFAC;
    border: 1px solid rgba(34, 197, 94, 0.38);
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#PillWarn {
    background-color: rgba(245, 158, 11, 0.14);
    color: #FCD34D;
    border: 1px solid rgba(245, 158, 11, 0.38);
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#PillInfo {
    background-color: rgba(56, 189, 248, 0.14);
    color: #7DD3FC;
    border: 1px solid rgba(56, 189, 248, 0.38);
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#PillViolet {
    background-color: rgba(167, 139, 250, 0.15);
    color: #DDD6FE;
    border: 1px solid rgba(167, 139, 250, 0.40);
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton {
    background-color: #1A243B;
    color: #E2E8F0;
    border: 1px solid #314261;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #24324F;
    border-color: #475E85;
}
QPushButton:pressed {
    background-color: #151E32;
}
QPushButton:disabled {
    color: #475569;
    border-color: #1E293B;
    background-color: #111827;
}
QPushButton#PrimaryBtn {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #22C55E, stop:1 #10B981);
    color: #032211;
    border: 1px solid #34D399;
    font-weight: 700;
}
QPushButton#PrimaryBtn:hover {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #16A34A, stop:1 #059669);
}
QPushButton#DangerBtn {
    background-color: rgba(239, 68, 68, 0.14);
    color: #FCA5A5;
    border: 1px solid rgba(239, 68, 68, 0.40);
}
QPushButton#DangerBtn:hover {
    background-color: rgba(239, 68, 68, 0.28);
}
QPushButton#NavBtn {
    text-align: left;
    padding: 10px 14px;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 8px;
    background-color: transparent;
    color: #94A3B8;
    font-size: 13.5px;
    font-weight: 500;
}
QPushButton#NavBtn:hover {
    background-color: rgba(30, 41, 59, 0.55);
    color: #F8FAFC;
}
QPushButton#NavBtn:checked {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 rgba(34, 197, 94, 0.16), stop:1 rgba(30, 41, 59, 0.72));
    color: #F8FAFC;
    border: 1px solid #2A3B58;
    border-left: 3px solid #22C55E;
    font-weight: 600;
}
QPushButton#ChipBtn {
    padding: 4px 11px;
    border-radius: 13px;
    border: 1px solid #2E3D59;
    background-color: #0C1322;
    color: #94A3B8;
    font-size: 12px;
}
QPushButton#ChipBtn:checked {
    background-color: rgba(56, 189, 248, 0.14);
    border-color: #38BDF8;
    color: #F8FAFC;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background-color: #0A101E;
    color: #F1F5F9;
    border: 1px solid #26344E;
    border-radius: 8px;
    padding: 6px 10px;
    selection-background-color: #2563EB;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #38BDF8;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #131B2E;
    color: #F1F5F9;
    border: 1px solid #334155;
    selection-background-color: #1E3A5F;
}
QListWidget {
    background-color: transparent;
    border: none;
    outline: none;
}
QListWidget::item {
    background-color: #0F1627;
    border: 1px solid #1E293B;
    border-radius: 10px;
    margin: 4px 0;
    padding: 2px;
}
QListWidget::item:hover {
    border-color: #334155;
    background-color: #152038;
}
QListWidget::item:selected {
    background-color: #17233C;
    border: 1px solid #22C55E;
}
QTableWidget {
    background-color: #0B111F;
    alternate-background-color: #0F1729;
    gridline-color: #182236;
    border: 1px solid #1E293B;
    border-radius: 8px;
    outline: none;
}
QHeaderView::section {
    background-color: #131C30;
    color: #94A3B8;
    border: none;
    border-bottom: 1px solid #26344E;
    padding: 7px 10px;
    font-weight: 600;
    font-size: 11.5px;
}
QTableWidget::item {
    padding: 5px 10px;
    border: none;
}
QTableWidget::item:selected {
    background-color: rgba(56, 189, 248, 0.18);
    color: #F8FAFC;
}
QPlainTextEdit#LogBox {
    background-color: #070B13;
    border: 1px solid #1E293B;
    border-radius: 8px;
    font-family: "JetBrains Maple Mono", monospace;
    font-size: 12px;
    color: #CBD5E1;
}
QSplitter::handle {
    background-color: #1E293B;
    margin: 2px;
    border-radius: 2px;
}
QSplitter::handle:hover {
    background-color: #38BDF8;
}
QScrollArea {
    border: none;
    background: transparent;
}
QScrollArea > QWidget > QWidget {
    background: transparent;
}
QScrollBar:vertical {
    background: #090D16;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #2B3B57;
    min-height: 28px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #475E85;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    height: 0px;
    width: 0px;
}
QScrollBar:horizontal {
    background: #090D16;
    height: 8px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal {
    background: #2B3B57;
    min-width: 28px;
    border-radius: 4px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #0A101E;
    border: 1px solid #1E293B;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #22C55E, stop:1 #38BDF8);
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #22C55E;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
"""


def apply_card_shadow(widget: QtWidgets.QWidget) -> None:
    eff = QtWidgets.QGraphicsDropShadowEffect(widget)
    eff.setBlurRadius(22)
    eff.setOffset(0, 4)
    eff.setColor(QtGui.QColor(0, 0, 0, 85))
    widget.setGraphicsEffect(eff)


def apply_theme(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    font = QtGui.QFont(UI_FONT_FAMILY, 10)
    font.setStyleStrategy(QtGui.QFont.PreferAntialias)
    app.setFont(font)
    app.setStyleSheet(STUDIO_QSS)
