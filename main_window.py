from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QFrame, QSizePolicy,
)
from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve, QPoint, QSize
from PySide6.QtGui import QFont, QIcon, QColor, QPalette

from detection_tab import DetectionTab
from sift_tab import SiftTab


STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0f1117;
    color: #e8e8f0;
    font-family: 'Segoe UI', 'SF Pro Display', Helvetica, Arial, sans-serif;
    font-size: 13px;
}

QFrame#ControlPanel {
    background-color: #181c27;
    border-radius: 12px;
    border: 1px solid #252a38;
}

QFrame#DisplayPanel {
    background-color: #12151e;
    border-radius: 12px;
    border: 1px solid #252a38;
}

QFrame#UploadPanel {
    background-color: #181c27;
    border-radius: 10px;
    border: 1px solid #252a38;
    padding: 10px;
}

QLabel#PanelTitle {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.2px;
    color: #6c7a9c;
    text-transform: uppercase;
}

QLabel#TabHeader {
    font-size: 22px;
    font-weight: 700;
    color: #e8e8f0;
    letter-spacing: -0.5px;
}

QLabel#TabSubHeader {
    font-size: 12px;
    color: #5a637a;
}

QLabel#FieldLabel {
    font-size: 11px;
    color: #5a637a;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}

QLabel#DisplayLabel {
    background-color: #0b0d13;
    border-radius: 10px;
    color: #3a4155;
    font-size: 14px;
    border: 1.5px dashed #252a38;
    padding: 16px;
}

QLabel#UploadPreview {
    background-color: #0f1117;
    border-radius: 8px;
    border: 1px dashed #2a3045;
    color: #3a4155;
}

QLabel#NoDetection {
    color: #3a4155;
    font-size: 12px;
    padding: 6px;
}

QLabel#DetectionCard {
    background-color: #1e2235;
    border-radius: 8px;
    border-left: 3px solid #dc3545;
    padding: 8px 10px;
    color: #c8cfe0;
    font-size: 12px;
    line-height: 1.5;
}

QLabel#StatusIdle {
    background-color: #1e2235;
    color: #6c7a9c;
    border-radius: 6px;
    padding: 6px 0;
    font-size: 12px;
    font-weight: 600;
}

QLabel#StatusRunning {
    background-color: #0f2b1a;
    color: #2ecc71;
    border-radius: 6px;
    padding: 6px 0;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #1a5c35;
}

QLabel#StatusError {
    background-color: #2b0f0f;
    color: #e74c3c;
    border-radius: 6px;
    padding: 6px 0;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #5c1a1a;
}

QPushButton#ActionBtn {
    background-color: #1e2235;
    color: #c0c8dc;
    border: 1px solid #2e3550;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#ActionBtn:hover {
    background-color: #252c42;
    border-color: #3d4a6a;
    color: #e8e8f0;
}
QPushButton#ActionBtn:pressed {
    background-color: #1a1f30;
}

QPushButton#StartBtn {
    background-color: #1a3d5c;
    color: #60b8f5;
    border: 1px solid #1e4d73;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
    font-weight: 700;
}
QPushButton#StartBtn:hover {
    background-color: #1e4d73;
    border-color: #2a6699;
    color: #90d0ff;
}
QPushButton#StartBtn:pressed {
    background-color: #152d42;
}
QPushButton#StartBtn:disabled {
    background-color: #141720;
    color: #3a4155;
    border-color: #1e2235;
}

QPushButton#StopBtn {
    background-color: #3d1a1a;
    color: #f06060;
    border: 1px solid #5c2222;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
    font-weight: 700;
}
QPushButton#StopBtn:hover {
    background-color: #4d2020;
    border-color: #7a2e2e;
    color: #ff8080;
}
QPushButton#StopBtn:pressed {
    background-color: #2b1010;
}
QPushButton#StopBtn:disabled {
    background-color: #141720;
    color: #3a4155;
    border-color: #1e2235;
}

QComboBox#SourceCombo {
    background-color: #1e2235;
    color: #c0c8dc;
    border: 1px solid #2e3550;
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12px;
}
QComboBox#SourceCombo::drop-down {
    border: none;
    width: 20px;
}
QComboBox#SourceCombo QAbstractItemView {
    background-color: #1e2235;
    color: #c0c8dc;
    selection-background-color: #252c42;
    border: 1px solid #2e3550;
    border-radius: 6px;
}

QScrollArea#DetectionScroll {
    background-color: transparent;
    border: none;
}
QScrollArea#DetectionScroll > QWidget > QWidget {
    background-color: transparent;
}
QScrollBar:vertical {
    background: #0f1117;
    width: 6px;
    border-radius: 3px;
}
QScrollBar::handle:vertical {
    background: #2e3550;
    border-radius: 3px;
    min-height: 30px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QTabWidget::pane {
    border: none;
    background: transparent;
}
QTabWidget::tab-bar {
    alignment: left;
}
QTabBar::tab {
    background-color: transparent;
    color: #4a5370;
    padding: 12px 28px;
    font-size: 13px;
    font-weight: 600;
    border-bottom: 2px solid transparent;
    margin-right: 4px;
}
QTabBar::tab:selected {
    color: #e8e8f0;
    border-bottom: 2px solid #3b82f6;
}
QTabBar::tab:hover:!selected {
    color: #8899bb;
    background-color: #151820;
}

QFrame#AppHeader {
    background-color: #0a0c12;
    border-bottom: 1px solid #1a1e2c;
}

QTextEdit#LogBox {
    background-color: #0b0d14;
    color: #7a9ac0;
    border: 1px solid #1e2540;
    border-radius: 8px;
    font-family: 'Consolas', 'Fira Code', monospace;
    font-size: 12px;
    padding: 8px;
}

QFrame#Separator {
    color: #1e2540;
    background-color: #1e2540;
    max-height: 1px;
}

QSplitter::handle {
    background-color: #1e2540;
    height: 1px;
}
"""


class HeaderBar(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AppHeader")
        self.setFixedHeight(60)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(24, 0, 24, 0)
        layout.setSpacing(12)

        icon_label = QLabel("T")
        icon_label.setFont(QFont("Segoe UI", 20, QFont.Bold))
        layout.addWidget(icon_label)

        title = QLabel("Traffic Sign Analyzer")
        title.setFont(QFont("Segoe UI", 15, QFont.Bold))
        title.setStyleSheet("color: #e8e8f0; letter-spacing: -0.3px;")
        layout.addWidget(title)

        layout.addStretch()

        version = QLabel("v1.0")
        version.setStyleSheet("color: #3a4560; font-size: 11px;")
        layout.addWidget(version)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Traffic Sign Analyzer")
        self.setMinimumSize(QSize(1000, 680))
        self.resize(1280, 780)
        self.setStyleSheet(STYLESHEET)
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = HeaderBar()
        root.addWidget(header)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        detection_tab = DetectionTab()
        sift_tab = SiftTab()

        self.tabs.addTab(detection_tab, "  Sign Detection  ")
        self.tabs.addTab(sift_tab, "  Object Matching  ")

        self.tabs.currentChanged.connect(self._on_tab_changed)

        root.addWidget(self.tabs, stretch=1)

    def _on_tab_changed(self, index):
        widget = self.tabs.widget(index)
        if widget:
            effect = widget.graphicsEffect()
            if effect is None:
                from PySide6.QtWidgets import QGraphicsOpacityEffect
                effect = QGraphicsOpacityEffect(widget)
                widget.setGraphicsEffect(effect)

            anim = QPropertyAnimation(effect, b"opacity", self)
            anim.setDuration(220)
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.OutCubic)
            anim.start(QPropertyAnimation.DeleteWhenStopped)

    def closeEvent(self, event):
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if hasattr(w, "_worker") and w._worker:
                if hasattr(w._worker, "stop"):
                    w._worker.stop()
        event.accept()
