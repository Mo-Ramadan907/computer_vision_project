import cv2
import numpy as np
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QComboBox, QFrame, QSizePolicy,
    QScrollArea,
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap

from inference import run_inference, load_models, Detection
from preprocessing import prepare_crop


class WorkerThread(QThread):
    frame_ready = Signal(np.ndarray, list)
    error = Signal(str)

    def __init__(self, source, filter_method):
        super().__init__()
        self.source = source
        self.filter_method = filter_method
        self._running = False

    def run(self):
        self._running = True
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.error.emit("Cannot open video source.")
            return
        while self._running:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, detections = run_inference(frame, self.filter_method)
            self.frame_ready.emit(annotated, detections)
            self.msleep(30)
        cap.release()

    def stop(self):
        self._running = False
        self.wait()


class DetectionTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._build_ui()
        load_models()

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(16)

        left = QFrame()
        left.setObjectName("ControlPanel")
        left.setFixedWidth(240)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(16, 20, 16, 20)
        left_layout.setSpacing(14)
        left_layout.setAlignment(Qt.AlignTop)

        title = QLabel("Input Source")
        title.setObjectName("PanelTitle")
        left_layout.addWidget(title)

        self.source_combo = QComboBox()
        self.source_combo.addItems(["Upload Image", "Upload Video", "Live Camera"])
        self.source_combo.setObjectName("SourceCombo")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        left_layout.addWidget(self.source_combo)

        self.upload_btn = QPushButton("Browse File")
        self.upload_btn.setObjectName("ActionBtn")
        self.upload_btn.clicked.connect(self._browse_file)
        left_layout.addWidget(self.upload_btn)

        filter_label = QLabel("Noise Filter")
        filter_label.setObjectName("FieldLabel")
        left_layout.addWidget(filter_label)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["Gaussian", "Median", "None"])
        self.filter_combo.setObjectName("SourceCombo")
        left_layout.addWidget(self.filter_combo)

        left_layout.addSpacing(10)

        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("StartBtn")
        self.start_btn.clicked.connect(self._start)
        left_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.clicked.connect(self._stop)
        self.stop_btn.setEnabled(False)
        left_layout.addWidget(self.stop_btn)

        left_layout.addSpacing(20)

        status_title = QLabel("Status")
        status_title.setObjectName("FieldLabel")
        left_layout.addWidget(status_title)

        self.status_badge = QLabel("Idle")
        self.status_badge.setObjectName("StatusIdle")
        self.status_badge.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.status_badge)

        left_layout.addSpacing(20)
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setObjectName("Separator")
        left_layout.addWidget(sep)

        results_title = QLabel("Detections")
        results_title.setObjectName("PanelTitle")
        left_layout.addWidget(results_title)

        self.detection_scroll = QScrollArea()
        self.detection_scroll.setWidgetResizable(True)
        self.detection_scroll.setObjectName("DetectionScroll")
        self.detection_scroll.setMinimumHeight(160)

        self.detection_container = QWidget()
        self.detection_layout = QVBoxLayout(self.detection_container)
        self.detection_layout.setAlignment(Qt.AlignTop)
        self.detection_layout.setSpacing(6)
        self.detection_scroll.setWidget(self.detection_container)
        left_layout.addWidget(self.detection_scroll)

        root.addWidget(left)

        right = QFrame()
        right.setObjectName("DisplayPanel")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.display_label = QLabel()
        self.display_label.setAlignment(Qt.AlignCenter)
        self.display_label.setObjectName("DisplayLabel")
        self.display_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.display_label.setText("No image loaded")
        right_layout.addWidget(self.display_label)

        root.addWidget(right, stretch=1)

        self._current_image = None

    def _on_source_changed(self, index):
        self.upload_btn.setVisible(index in (0, 1))

    def _browse_file(self):
        idx = self.source_combo.currentIndex()
        if idx == 0:
            path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Video (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self._file_path = path
            if idx == 0:
                self._show_image_preview(path)

    def _show_image_preview(self, path):
        frame = cv2.imread(path)
        if frame is not None:
            self._current_image = frame
            self._display_frame(frame)

    def _start(self):
        idx = self.source_combo.currentIndex()
        filter_method = self.filter_combo.currentText().lower()

        if idx == 0:
            if not hasattr(self, "_file_path") or not self._file_path:
                self._set_status("No file selected", "idle")
                return
            frame = cv2.imread(self._file_path)
            if frame is None:
                self._set_status("Cannot read image", "error")
                return
            annotated, detections = run_inference(frame, filter_method)
            self._display_frame(annotated)
            self._update_detections(detections)
            self._set_status("Done", "running")
            return

        source = self._file_path if idx == 1 else 0
        if idx == 1 and not hasattr(self, "_file_path"):
            self._set_status("No file selected", "idle")
            return

        self._worker = WorkerThread(source, filter_method)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.error.connect(lambda msg: self._set_status(msg, "error"))
        self._worker.start()

        self._set_status("Running", "running")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def _stop(self):
        if self._worker:
            self._worker.stop()
            self._worker = None
        self._set_status("Stopped", "idle")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _on_frame(self, frame, detections):
        self._display_frame(frame)
        self._update_detections(detections)

    def _display_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        scaled = pix.scaled(self.display_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.display_label.setPixmap(scaled)

    def _update_detections(self, detections):
        while self.detection_layout.count():
            item = self.detection_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not detections:
            lbl = QLabel("No signs detected")
            lbl.setObjectName("NoDetection")
            self.detection_layout.addWidget(lbl)
            return

        for det in detections:
            card = QLabel(f"{det.label}\n{det.confidence:.0%} confidence")
            card.setObjectName("DetectionCard")
            card.setWordWrap(True)
            self.detection_layout.addWidget(card)

    def _set_status(self, text, state):
        self.status_badge.setText(text)
        names = {"running": "StatusRunning", "error": "StatusError", "idle": "StatusIdle"}
        self.status_badge.setObjectName(names.get(state, "StatusIdle"))
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._current_image is not None:
            self._display_frame(self._current_image)
