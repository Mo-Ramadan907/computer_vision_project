import cv2
import numpy as np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QFrame, QSizePolicy, QTextEdit, QSplitter,
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap

from sift_matching import detect_and_match, SiftResult


class SiftWorker(QThread):
    result_ready = Signal(object)
    error = Signal(str)

    def __init__(self, img_a, img_b):
        super().__init__()
        self.img_a = img_a
        self.img_b = img_b

    def run(self):
        try:
            result = detect_and_match(self.img_a, self.img_b)
            self.result_ready.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class SiftTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._img_a = None
        self._img_b = None
        self._worker = None
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(16)

        header = QLabel("Object Matching")
        header.setObjectName("TabHeader")
        root.addWidget(header)

        sub = QLabel("Upload two images to check whether they contain the same object.")
        sub.setObjectName("TabSubHeader")
        root.addWidget(sub)

        upload_row = QHBoxLayout()
        upload_row.setSpacing(16)

        self.panel_a = self._make_upload_panel("Image A", "A")
        self.panel_b = self._make_upload_panel("Image B", "B")
        upload_row.addWidget(self.panel_a["frame"])
        upload_row.addWidget(self.panel_b["frame"])
        root.addLayout(upload_row)

        btn_row = QHBoxLayout()
        btn_row.setAlignment(Qt.AlignCenter)
        self.match_btn = QPushButton("Find Matches")
        self.match_btn.setObjectName("StartBtn")
        self.match_btn.setFixedWidth(200)
        self.match_btn.clicked.connect(self._run_match)
        btn_row.addWidget(self.match_btn)
        root.addLayout(btn_row)

        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)

        self.result_display = QLabel("Match result will appear here")
        self.result_display.setAlignment(Qt.AlignCenter)
        self.result_display.setObjectName("DisplayLabel")
        self.result_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.result_display.setMinimumHeight(200)
        splitter.addWidget(self.result_display)

        self.log_box = QTextEdit()
        self.log_box.setObjectName("LogBox")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(130)
        self.log_box.setPlaceholderText("Match log will appear here...")
        splitter.addWidget(self.log_box)

        root.addWidget(splitter, stretch=1)

    def _make_upload_panel(self, title, key):
        frame = QFrame()
        frame.setObjectName("UploadPanel")
        layout = QVBoxLayout(frame)
        layout.setSpacing(8)

        lbl_title = QLabel(title)
        lbl_title.setObjectName("PanelTitle")
        layout.addWidget(lbl_title)

        preview = QLabel("No image")
        preview.setAlignment(Qt.AlignCenter)
        preview.setObjectName("UploadPreview")
        preview.setFixedHeight(160)
        preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout.addWidget(preview)

        btn = QPushButton("Browse...")
        btn.setObjectName("ActionBtn")
        btn.clicked.connect(lambda: self._load_image(key))
        layout.addWidget(btn)

        panel = {"frame": frame, "preview": preview}
        if key == "A":
            self._panel_a_ref = panel
        else:
            self._panel_b_ref = panel
        return panel

    def _load_image(self, key):
        path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            self._log("Cannot read image: " + path)
            return
        if key == "A":
            self._img_a = img
            self._set_preview(self._panel_a_ref["preview"], img)
        else:
            self._img_b = img
            self._set_preview(self._panel_b_ref["preview"], img)

    def _set_preview(self, label, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            label.width(), label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        label.setPixmap(pix)

    def _run_match(self):
        if self._img_a is None or self._img_b is None:
            self._log("Please upload both images before matching.")
            return
        self.match_btn.setEnabled(False)
        self.match_btn.setText("Processing...")
        self._worker = SiftWorker(self._img_a, self._img_b)
        self._worker.result_ready.connect(self._on_result)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_result(self, result):
        self.match_btn.setEnabled(True)
        self.match_btn.setText("Find Matches")

        rgb = cv2.cvtColor(result.match_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.result_display.width(),
            self.result_display.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.result_display.setPixmap(pix)

        verdict = "Object Found" if result.object_found else "Object Not Found"
        self.log_box.append(f"{verdict}")
        self.log_box.append(f"  Keypoint pairs tested : {result.total_matches}")
        self.log_box.append(f"  Strong matches        : {result.good_matches}")
        self.log_box.append(f"  {result.message}")
        self.log_box.append("-" * 48)

    def _on_error(self, msg):
        self.match_btn.setEnabled(True)
        self.match_btn.setText("Find Matches")
        self._log(f"Error: {msg}")

    def _log(self, text):
        self.log_box.append(text)
