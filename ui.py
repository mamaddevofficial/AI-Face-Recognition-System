"""Dashboard user interface: theme, live view with overlays, status panels, settings and main window."""
from __future__ import annotations

import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
from PySide6.QtCore import QPointF, QProcess, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QIcon, QImage, QLinearGradient, QPainter,
                           QPen, QPolygonF)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QVBoxLayout,
                               QWidget)

from camera import ProcessingThread
from database import Database, DatabaseError, ValidationError
from face_detection import LANDMARK_GROUPS
from inference import gpu_name
from person_manager import PersonManagerWidget
from pipeline import FacePipeline, FrameResult, PersonSummary, RegistrationCandidate, TrackView
from registration import run_registration_flow
from security import AuthenticationError
from settings import APP_NAME, APP_VERSION, ASSETS_DIR, Settings, SettingsStore

log = logging.getLogger(__name__)

ACCENT_GREEN = QColor(0, 230, 150)
ACCENT_BLUE = QColor(70, 160, 255)
ACCENT_AMBER = QColor(255, 170, 64)

STYLE = """
QWidget { background: #0b0e13; color: #d7dde5; font-family: "Segoe UI", "Inter", "Roboto", sans-serif; font-size: 13px; }
QLabel { background: transparent; }
QCheckBox { background: transparent; spacing: 8px; }
QFrame#card { background: #11161d; border: 1px solid #1c2530; border-radius: 10px; }
QFrame#header { background: #0d1218; border-bottom: 1px solid #1c2530; }
QFrame#sidebar { background: #0d1218; border-right: 1px solid #1c2530; }
QLabel#cardTitle { color: #3fd9a8; font-size: 10px; font-weight: 600; letter-spacing: 2px; }
QLabel#pageTitle { font-size: 20px; font-weight: 600; color: #f0f5fa; }
QLabel#appTitle { font-size: 15px; font-weight: 600; letter-spacing: 3px; color: #f0f5fa; }
QLabel#muted { color: #7d8896; }
QLabel#statValue { font-size: 28px; font-weight: 600; color: #f0f5fa; }
QLabel#statName { color: #7d8896; font-size: 11px; }
QLabel#errorText { color: #ff6b6b; }
QLabel#okText { color: #3fd9a8; }
QLabel#photoFrame { background: #080b0f; border: 1px solid #1c2530; border-radius: 8px; }
QPushButton { background: #151c26; border: 1px solid #243040; border-radius: 6px; padding: 7px 14px; }
QPushButton:hover { border-color: #2fcf9e; }
QPushButton:disabled { color: #566170; border-color: #1a222c; }
QPushButton#primary { background: #0f3d33; border: 1px solid #1fbf8f; color: #c4ffec; font-weight: 600; }
QPushButton#primary:hover { background: #14503f; }
QPushButton#danger { background: #35141a; border: 1px solid #8f2f3a; color: #ffb3bb; }
QPushButton#danger:hover { background: #4a1a22; }
QPushButton#nav { background: transparent; border: none; border-left: 3px solid transparent; border-radius: 0;
                  text-align: left; padding: 12px 18px; color: #8a96a5; font-weight: 600; letter-spacing: 1px; }
QPushButton#nav:hover { color: #e6edf3; }
QPushButton#nav:checked { color: #3fd9a8; border-left: 3px solid #3fd9a8; background: #101821; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
    background: #0d1218; border: 1px solid #232d3a; border-radius: 6px; padding: 5px 8px;
    selection-background-color: #1fbf8f; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus { border-color: #2fcf9e; }
QComboBox QAbstractItemView { background: #0d1218; selection-background-color: #14503f; }
QListWidget { background: #0d1218; border: 1px solid #1c2530; border-radius: 8px; outline: none; }
QListWidget::item { padding: 8px 10px; border-bottom: 1px solid #141b24; }
QListWidget::item:selected { background: #123a31; color: #eafff7; }
QProgressBar { background: #0d1218; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; text-align: center; }
QProgressBar::chunk { background: #2fcf9e; border-radius: 3px; }
QGroupBox { border: 1px solid #1c2530; border-radius: 10px; margin-top: 14px; padding: 16px 12px 10px 12px; background: #11161d; }
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; color: #3fd9a8; font-size: 10px;
                   font-weight: 600; letter-spacing: 2px; background: #11161d; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar::handle:vertical { background: #243040; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QStatusBar { background: #0d1218; border-top: 1px solid #1c2530; }
QMessageBox, QInputDialog { background: #0b0e13; }
"""


# ====================================================================== login
class LoginDialog(QDialog):
    """Operator sign-in. On first start it creates the first operator account."""

    def __init__(self, db: Database, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.db = db
        self.first_run = not db.has_operators()
        self.attempts = 0
        self.setWindowTitle(APP_NAME)
        self.setMinimumWidth(400)
        self.setModal(True)

        title = QLabel("AI FACE RECOGNITION")
        title.setObjectName("appTitle")
        subtitle = QLabel("Create the first operator account to protect the biometric database."
                          if self.first_run else "Sign in to access the system.")
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        self.username = QLineEdit()
        self.username.setPlaceholderText("Username")
        self.password = QLineEdit()
        self.password.setPlaceholderText("Password")
        self.password.setEchoMode(QLineEdit.Password)
        self.confirm = QLineEdit()
        self.confirm.setPlaceholderText("Repeat password")
        self.confirm.setEchoMode(QLineEdit.Password)
        self.confirm.setVisible(self.first_run)
        self.error = QLabel("")
        self.error.setObjectName("errorText")
        self.error.setWordWrap(True)
        button = QPushButton("CREATE ACCOUNT" if self.first_run else "SIGN IN")
        button.setObjectName("primary")
        button.setDefault(True)
        button.clicked.connect(self._submit)
        quit_button = QPushButton("Exit")
        quit_button.clicked.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 26, 28, 22)
        layout.setSpacing(10)
        for w in (title, subtitle, self.username, self.password, self.confirm, self.error):
            layout.addWidget(w)
        row = QHBoxLayout()
        row.addWidget(quit_button)
        row.addStretch(1)
        row.addWidget(button)
        layout.addLayout(row)
        self.username.setFocus()

    def _submit(self) -> None:
        user, pw = self.username.text().strip(), self.password.text()
        try:
            if self.first_run:
                if pw != self.confirm.text():
                    raise ValidationError("The passwords do not match.")
                self.db.create_first_operator(user, pw)
            else:
                self.db.authenticate(user, pw)
        except (AuthenticationError, ValidationError) as exc:
            self.attempts += 1
            self.error.setText(str(exc))
            self.password.clear()
            if self.attempts >= 5:
                self.reject()
            return
        self.accept()


# ====================================================================== live view
class LiveView(QWidget):
    """Paints the camera image with futuristic face-analysis overlays."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(640, 400)
        self._image: Optional[QImage] = None
        self._frame_ref: Optional[np.ndarray] = None
        self._tracks: List[TrackView] = []
        self._message = "Starting..."
        self._phase = 0.0
        self.show_landmarks = True
        self.show_scan = True
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)
        self._font = QFont("Segoe UI", 9)
        self._bold = QFont("Segoe UI", 10, QFont.DemiBold)
        self._small = QFont("Segoe UI", 8)

    def set_message(self, text: str) -> None:
        self._message = text
        if self._image is None:
            self.update()

    def clear(self) -> None:
        self._image, self._frame_ref, self._tracks = None, None, []
        self.update()

    def set_result(self, result: FrameResult) -> None:
        frame = result.frame
        h, w = frame.shape[:2]
        self._frame_ref = frame
        self._image = QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888)
        self._tracks = result.tracks

    def _tick(self) -> None:
        self._phase = (self._phase + 0.02) % 2.0
        self.update()

    # ------------------------------------------------------------------ painting
    @staticmethod
    def _color(state: str) -> QColor:
        return {"known": ACCENT_GREEN, "unknown": ACCENT_AMBER}.get(state, ACCENT_BLUE)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        painter.fillRect(self.rect(), QColor(6, 8, 11))
        if self._image is None:
            painter.setPen(QColor(125, 136, 150))
            painter.setFont(QFont("Segoe UI", 12))
            painter.drawText(self.rect(), Qt.AlignCenter, self._message)
            return
        iw, ih = self._image.width(), self._image.height()
        scale = min(self.width() / iw, self.height() / ih)
        dw, dh = iw * scale, ih * scale
        ox, oy = (self.width() - dw) / 2, (self.height() - dh) / 2
        bounds = QRectF(ox, oy, dw, dh)
        painter.drawImage(bounds, self._image)

        boxes = []
        for t in self._tracks:
            x1, y1, x2, y2 = t.bbox
            boxes.append(QRectF(ox + x1 * scale, oy + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale))
        placed: List[QRectF] = []
        for t, box in zip(self._tracks, boxes):
            self._draw_face(painter, t, box, ox, oy, scale)
        for t, box in zip(self._tracks, boxes):
            others = [b for b in boxes if b is not box] + placed
            panel = self._draw_panel(painter, t, box, bounds, others)
            placed.append(panel)
        self._draw_hud(painter, bounds)

    def _draw_hud(self, painter: QPainter, bounds: QRectF) -> None:
        painter.setFont(self._small)
        painter.setPen(QColor(255, 90, 90))
        painter.setBrush(QColor(255, 90, 90))
        pulse = 4 if int(self._phase * 2) % 2 == 0 else 3
        painter.drawEllipse(QPointF(bounds.x() + 16, bounds.y() + 16), pulse, pulse)
        painter.setPen(QColor(230, 237, 243))
        painter.drawText(QPointF(bounds.x() + 28, bounds.y() + 20), "LIVE")

    def _draw_face(self, painter: QPainter, t: TrackView, box: QRectF, ox: float, oy: float, scale: float) -> None:
        color = self._color(t.state)
        painter.setBrush(QColor(color.red(), color.green(), color.blue(), 16))
        painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 70), 1))
        painter.drawRoundedRect(box, 4, 4)

        # landmarks and analysis lines
        if self.show_landmarks and t.landmarks is not None:
            pts = [QPointF(ox + x * scale, oy + y * scale) for x, y in t.landmarks]
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 120), 1))
            for indices, closed in LANDMARK_GROUPS.values():
                poly = QPolygonF([pts[i] for i in indices if i < len(pts)])
                painter.drawPolygon(poly) if closed else painter.drawPolyline(poly)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255, 190))
            for p in pts:
                painter.drawEllipse(p, 1.3, 1.3)
        k = [QPointF(ox + x * scale, oy + y * scale) for x, y in t.kps]
        painter.setBrush(Qt.NoBrush)
        pen = QPen(QColor(color.red(), color.green(), color.blue(), 110), 1, Qt.DashLine)
        painter.setPen(pen)
        eye_mid = QPointF((k[0].x() + k[1].x()) / 2, (k[0].y() + k[1].y()) / 2)
        mouth_mid = QPointF((k[3].x() + k[4].x()) / 2, (k[3].y() + k[4].y()) / 2)
        painter.drawLine(k[0], k[1])
        painter.drawLine(eye_mid, mouth_mid)
        painter.drawPolygon(QPolygonF([k[0], k[1], k[4], k[3]]))

        # scanning line
        if self.show_scan:
            ping = self._phase if self._phase <= 1.0 else 2.0 - self._phase
            y = box.top() + box.height() * ping
            gradient = QLinearGradient(box.left(), y, box.right(), y)
            transparent = QColor(color.red(), color.green(), color.blue(), 0)
            strong = QColor(color.red(), color.green(), color.blue(), 200)
            gradient.setColorAt(0.0, transparent)
            gradient.setColorAt(0.5, strong)
            gradient.setColorAt(1.0, transparent)
            painter.setPen(QPen(QBrush(gradient), 2))
            painter.drawLine(QPointF(box.left(), y), QPointF(box.right(), y))

        # corner brackets
        length = max(10.0, min(box.width(), box.height()) * 0.22)
        painter.setPen(QPen(color, 2.4, Qt.SolidLine, Qt.RoundCap))
        for cx, cy, dx, dy in ((box.left(), box.top(), 1, 1), (box.right(), box.top(), -1, 1),
                               (box.left(), box.bottom(), 1, -1), (box.right(), box.bottom(), -1, -1)):
            painter.drawLine(QPointF(cx, cy), QPointF(cx + dx * length, cy))
            painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * length))

        # tracking tag
        painter.setFont(self._small)
        tag = f"TRK {t.track_id:02d}"
        painter.setPen(color)
        painter.drawText(QPointF(box.left() + 2, box.top() - 5), tag)

    def _panel_lines(self, t: TrackView) -> Tuple[str, List[Tuple[str, bool]], Optional[float]]:
        if t.state == "known" and t.person:
            p = t.person
            return "KNOWN PERSON", [(p.full_name, True), (f"Age: {p.age}", False),
                                    (f"Height: {p.height_cm:g} cm", False),
                                    (f"Recognition Confidence: {t.confidence:.0f}%", False)], t.confidence
        if t.state == "unknown":
            return "UNKNOWN PERSON", [("Not Registered", True)], None
        lines = [("Analyzing...", True)]
        if t.quality_reason:
            lines.append((t.quality_reason, False))
        return "SCANNING", lines, None

    def _draw_panel(self, painter: QPainter, t: TrackView, box: QRectF, bounds: QRectF,
                    obstacles: List[QRectF]) -> QRectF:
        header, lines, confidence = self._panel_lines(t)
        color = self._color(t.state)
        fm_small, fm_bold, fm = QFontMetrics(self._small), QFontMetrics(self._bold), QFontMetrics(self._font)
        width = max(fm_small.horizontalAdvance(header) + 8,
                    *[(fm_bold if b else fm).horizontalAdvance(text) for text, b in lines]) + 22
        height = 14 + fm_small.height() + sum((fm_bold if b else fm).height() + 2 for _, b in lines) + \
            (8 if confidence is not None else 0) + 8
        gap = 10
        candidates = [QPointF(box.right() + gap, box.top()), QPointF(box.left() - gap - width, box.top()),
                      QPointF(box.left(), box.bottom() + gap), QPointF(box.left(), box.top() - gap - height),
                      QPointF(box.right() - width, box.bottom() - height - 6)]
        best, best_overlap = None, float("inf")
        for c in candidates:
            x = min(max(c.x(), bounds.left() + 4), bounds.right() - width - 4)
            y = min(max(c.y(), bounds.top() + 4), bounds.bottom() - height - 4)
            rect = QRectF(x, y, width, height)
            overlap = sum(rect.intersected(o).width() * rect.intersected(o).height() for o in obstacles
                          if rect.intersects(o))
            if overlap < best_overlap:
                best, best_overlap = rect, overlap
            if overlap == 0:
                break
        rect = best  # type: ignore[assignment]
        painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 160), 1))
        painter.setBrush(QColor(8, 12, 17, 225))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(QRectF(rect.left(), rect.top() + 6, 3, rect.height() - 12), 1.5, 1.5)
        y = rect.top() + 8
        painter.setFont(self._small)
        painter.setPen(color)
        y += fm_small.ascent()
        painter.drawText(QPointF(rect.left() + 12, y), header)
        y += fm_small.descent() + 3
        for text, bold in lines:
            metrics = fm_bold if bold else fm
            painter.setFont(self._bold if bold else self._font)
            painter.setPen(QColor(240, 245, 250) if bold else QColor(176, 188, 201))
            y += metrics.ascent()
            painter.drawText(QPointF(rect.left() + 12, y), text)
            y += metrics.descent() + 2
        if confidence is not None:
            bar = QRectF(rect.left() + 12, rect.bottom() - 11, rect.width() - 24, 3)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255, 30))
            painter.drawRoundedRect(bar, 1.5, 1.5)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * min(confidence, 100) / 100, 3), 1.5, 1.5)
        return rect


# ====================================================================== small widgets
def card(title: str) -> Tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    label = QLabel(title)
    label.setObjectName("cardTitle")
    layout.addWidget(label)
    return frame, layout


class MeterRow(QWidget):
    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = QLabel(name)
        self.value = QLabel("-")
        self.value.setObjectName("muted")
        self.value.setAlignment(Qt.AlignRight)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.name)
        top.addWidget(self.value, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addLayout(top)
        layout.addWidget(self.bar)

    def set(self, percent: Optional[float], text: str) -> None:
        self.value.setText(text)
        self.bar.setValue(int(percent or 0))


class StatTile(QFrame):
    def __init__(self, name: str) -> None:
        super().__init__()
        self.setObjectName("card")
        self.value = QLabel("0")
        self.value.setObjectName("statValue")
        label = QLabel(name)
        label.setObjectName("statName")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(0)
        layout.addWidget(self.value)
        layout.addWidget(label)

    def set(self, number: int) -> None:
        self.value.setText(str(number))


# ====================================================================== settings page
class SettingsPanel(QScrollArea):
    settings_applied = Signal(bool)   # True when the engine has to be restarted
    backup_requested = Signal()
    restore_requested = Signal()

    ENGINE_KEYS = ("camera_source", "camera_width", "camera_height", "camera_fps", "provider_preference")

    def __init__(self, store: SettingsStore, db: Database) -> None:
        super().__init__()
        self.store, self.db = store, db
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self._fields: Dict[str, QWidget] = {}
        body = QWidget()
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 8, 0)
        root.setSpacing(12)
        title = QLabel("Settings")
        title.setObjectName("pageTitle")
        root.addWidget(title)

        s = store.settings
        root.addWidget(self._group("CAMERA", [
            ("camera_source", "Camera index or video file", self._text(s.camera_source)),
            ("camera_width", "Width (px)", self._int(s.camera_width, 320, 3840)),
            ("camera_height", "Height (px)", self._int(s.camera_height, 240, 2160)),
            ("camera_fps", "Frame rate", self._int(s.camera_fps, 5, 120)),
        ]))
        provider = QComboBox()
        provider.addItems(["auto", "cuda", "cpu"])
        provider.setCurrentText(s.provider_preference)
        root.addWidget(self._group("AI ENGINE", [
            ("provider_preference", "Inference provider (auto = CUDA when available)", provider),
            ("detection_size", "Detection size (px)", self._int(s.detection_size, 320, 1280, 32)),
            ("detection_threshold", "Detection threshold", self._dbl(s.detection_threshold, 0.2, 0.95, 0.05)),
            ("detect_every_n_frames", "Detect every N frames", self._int(s.detect_every_n_frames, 1, 10)),
            ("max_faces", "Maximum faces", self._int(s.max_faces, 1, 30)),
        ]))
        root.addWidget(self._group("RECOGNITION", [
            ("recognition_threshold", "Similarity threshold (higher = stricter)",
             self._dbl(s.recognition_threshold, 0.15, 0.85, 0.01)),
            ("recognition_margin", "Required margin to second best person", self._dbl(s.recognition_margin, 0, 0.3, 0.01)),
            ("vote_window", "Temporal window (frames analysed)", self._int(s.vote_window, 1, 15)),
            ("votes_required", "Agreeing results required", self._int(s.votes_required, 1, 15)),
            ("reverify_seconds", "Re-verify known faces every (s)", self._dbl(s.reverify_seconds, 0.5, 60, 0.5)),
        ]))
        root.addWidget(self._group("QUALITY FILTER", [
            ("min_face_pixels", "Minimum face size (px)", self._int(s.min_face_pixels, 20, 400)),
            ("min_sharpness", "Minimum sharpness", self._dbl(s.min_sharpness, 0, 500, 5)),
            ("min_brightness", "Minimum brightness", self._dbl(s.min_brightness, 0, 120, 5)),
            ("max_brightness", "Maximum brightness", self._dbl(s.max_brightness, 120, 255, 5)),
            ("max_yaw", "Maximum head turn", self._dbl(s.max_yaw, 0.1, 1.5, 0.05)),
        ]))
        root.addWidget(self._group("REGISTRATION", [
            ("auto_registration_prompt", "Open the registration dialog for unknown faces", self._check(s.auto_registration_prompt)),
            ("unknown_prompt_seconds", "Face must stay unknown for (s)", self._dbl(s.unknown_prompt_seconds, 0.5, 60, 0.5)),
            ("registration_cooldown_seconds", "Do not ask again after Cancel for (s)",
             self._dbl(s.registration_cooldown_seconds, 0, 3600, 5)),
        ]))
        root.addWidget(self._group("DISPLAY", [
            ("show_landmarks", "Show facial landmarks", self._check(s.show_landmarks)),
            ("show_scan_animation", "Show scanning animation", self._check(s.show_scan_animation)),
        ]))

        buttons = QHBoxLayout()
        apply_btn = QPushButton("Apply Settings")
        apply_btn.setObjectName("primary")
        apply_btn.clicked.connect(self._apply)
        reset_btn = QPushButton("Restore Defaults")
        reset_btn.clicked.connect(self._reset)
        buttons.addWidget(apply_btn)
        buttons.addWidget(reset_btn)
        buttons.addStretch(1)
        root.addLayout(buttons)
        self.feedback = QLabel("")
        root.addWidget(self.feedback)

        data = QGroupBox("DATA & SECURITY")
        grid = QGridLayout(data)
        backup = QPushButton("Create Backup")
        backup.clicked.connect(self.backup_requested.emit)
        restore = QPushButton("Restore Backup...")
        restore.clicked.connect(self.restore_requested.emit)
        add_op = QPushButton("Add Operator...")
        add_op.clicked.connect(self._add_operator)
        change_pw = QPushButton("Change Password...")
        change_pw.clicked.connect(self._change_password)
        for i, w in enumerate((backup, restore, add_op, change_pw)):
            grid.addWidget(w, i // 2, i % 2)
        note = QLabel("Face images and embeddings are encrypted with a key that is protected by the operator "
                      "passwords. Backups contain the encrypted data only.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        grid.addWidget(note, 2, 0, 1, 2)
        root.addWidget(data)
        root.addStretch(1)
        self.setWidget(body)

    # field factories ------------------------------------------------------
    def _text(self, value: str) -> QLineEdit:
        return QLineEdit(str(value))

    def _int(self, value: int, lo: int, hi: int, step: int = 1) -> QSpinBox:
        box = QSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setValue(int(value))
        return box

    def _dbl(self, value: float, lo: float, hi: float, step: float) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setDecimals(2)
        box.setValue(float(value))
        return box

    def _check(self, value: bool) -> QCheckBox:
        box = QCheckBox()
        box.setChecked(bool(value))
        return box

    def _group(self, title: str, rows) -> QGroupBox:
        group = QGroupBox(title)
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignLeft)
        for key, label, widget in rows:
            self._fields[key] = widget
            form.addRow(label, widget)
        return group

    # actions ---------------------------------------------------------------
    @staticmethod
    def _value(widget: QWidget):
        if isinstance(widget, QLineEdit):
            return widget.text()
        if isinstance(widget, QComboBox):
            return widget.currentText()
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        return widget.value()  # type: ignore[attr-defined]

    def _apply(self) -> None:
        before = {k: getattr(self.store.settings, k) for k in self.ENGINE_KEYS}
        for key, widget in self._fields.items():
            setattr(self.store.settings, key, self._value(widget))
        self.store.settings.sanitize()
        try:
            self.store.save()
        except OSError as exc:
            self.feedback.setObjectName("errorText")
            self.feedback.setText(f"Settings could not be saved: {exc}")
            return
        restart = any(getattr(self.store.settings, k) != before[k] for k in self.ENGINE_KEYS)
        self.feedback.setObjectName("okText")
        self.feedback.setText("Settings saved." + (" The camera and AI engine are restarting..." if restart else ""))
        self.feedback.style().unpolish(self.feedback)
        self.feedback.style().polish(self.feedback)
        self.settings_applied.emit(restart)

    def _reset(self) -> None:
        if QMessageBox.question(self, "Restore defaults", "Restore all settings to their default values?") \
                != QMessageBox.Yes:
            return
        defaults = Settings()
        for key, widget in self._fields.items():
            value = getattr(defaults, key)
            if isinstance(widget, QLineEdit):
                widget.setText(str(value))
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(str(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            else:
                widget.setValue(value)  # type: ignore[attr-defined]
        self._apply()

    def _add_operator(self) -> None:
        name, ok = QInputDialog.getText(self, "Add operator", "Username:")
        if not ok:
            return
        pw, ok = QInputDialog.getText(self, "Add operator", "Password (min. 8 characters, letters and digits):",
                                      QLineEdit.Password)
        if not ok:
            return
        try:
            self.db.add_operator(name.strip(), pw)
            QMessageBox.information(self, "Operator added", f"Operator '{name.strip()}' can now sign in.")
        except (ValidationError, DatabaseError) as exc:
            QMessageBox.warning(self, "Could not add operator", str(exc))

    def _change_password(self) -> None:
        old, ok = QInputDialog.getText(self, "Change password", "Current password:", QLineEdit.Password)
        if not ok:
            return
        new, ok = QInputDialog.getText(self, "Change password", "New password:", QLineEdit.Password)
        if not ok:
            return
        try:
            self.db.change_password(old, new)
            QMessageBox.information(self, "Password changed", "Your password was changed.")
        except (ValidationError, DatabaseError, AuthenticationError) as exc:
            QMessageBox.warning(self, "Could not change password", str(exc))


# ====================================================================== main window
class MainWindow(QMainWindow):
    def __init__(self, db: Database, store: SettingsStore, source_override: Optional[str] = None) -> None:
        super().__init__()
        self.db, self.store = db, store
        self.source_override = source_override
        self.pipeline = FacePipeline(store.settings)
        self.thread: Optional[ProcessingThread] = None
        self._latest: Optional[FrameResult] = None
        self._dialog_open = False
        self._announced: Dict[int, str] = {}
        self._gpu_handle = None
        self._ai_text = "Loading models..."
        self._engine_state = "Starting"

        self.setWindowTitle(f"{APP_NAME}  v{APP_VERSION}")
        self.resize(1480, 880)
        self.setMinimumSize(1100, 700)
        icon = ASSETS_DIR / "icon.png"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))

        # ---- header
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(52)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 0, 20, 0)
        title = QLabel("AI FACE RECOGNITION")
        title.setObjectName("appTitle")
        operator = QLabel(f"Operator: {db.operator}")
        operator.setObjectName("muted")
        hl.addWidget(title)
        hl.addStretch(1)
        hl.addWidget(operator)

        # ---- pages
        self.live = LiveView()
        self.register_btn = QPushButton("REGISTER UNKNOWN FACE")
        self.register_btn.setObjectName("primary")
        self.register_btn.clicked.connect(self._manual_registration)
        self.camera_btn = QPushButton("Stop Camera")
        self.camera_btn.clicked.connect(self._toggle_engine)
        controls = QHBoxLayout()
        controls.addWidget(self.register_btn)
        controls.addWidget(self.camera_btn)
        controls.addStretch(1)
        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(self.live, 1)
        left.addLayout(controls)

        status_card, sl = card("SYSTEM STATUS")
        self.camera_label = QLabel("Camera: -")
        self.ai_label = QLabel("AI inference: -")
        self.fps_label = QLabel("FPS: -")
        self.cpu_row, self.ram_row, self.gpu_row = MeterRow("CPU"), MeterRow("RAM"), MeterRow("GPU")
        for w in (self.camera_label, self.ai_label, self.fps_label, self.cpu_row, self.ram_row, self.gpu_row):
            sl.addWidget(w)

        stats_card, tl = card("STATISTICS")
        grid = QGridLayout()
        grid.setSpacing(8)
        self.t_registered, self.t_detected = StatTile("Registered people"), StatTile("Faces detected")
        self.t_known, self.t_unknown = StatTile("Known detected"), StatTile("Unknown detected")
        for i, tile in enumerate((self.t_registered, self.t_detected, self.t_known, self.t_unknown)):
            grid.addWidget(tile, i // 2, i % 2)
        tl.addLayout(grid)

        events_card, el = card("RECENT EVENTS")
        self.events = QListWidget()
        self.events.setMinimumHeight(120)
        el.addWidget(self.events)

        right = QVBoxLayout()
        right.setSpacing(12)
        right.addWidget(status_card)
        right.addWidget(stats_card)
        right.addWidget(events_card, 1)
        right_widget = QWidget()
        right_widget.setLayout(right)
        right_widget.setFixedWidth(340)

        dashboard = QWidget()
        dl = QHBoxLayout(dashboard)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(16)
        dl.addLayout(left, 1)
        dl.addWidget(right_widget)

        self.people_page = PersonManagerWidget(db, lambda: self.pipeline,
                                               lambda: self._latest.frame if self._latest else None)
        self.people_page.changed.connect(self._on_people_changed)
        self.settings_page = SettingsPanel(store, db)
        self.settings_page.settings_applied.connect(self._on_settings_applied)
        self.settings_page.backup_requested.connect(self._backup)
        self.settings_page.restore_requested.connect(self._restore)

        self.stack = QStackedWidget()
        for page in (dashboard, self.people_page, self.settings_page):
            wrapper = QWidget()
            lay = QVBoxLayout(wrapper)
            lay.setContentsMargins(20, 18, 20, 14)
            lay.addWidget(page)
            self.stack.addWidget(wrapper)

        # ---- sidebar navigation
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(170)
        nl = QVBoxLayout(sidebar)
        nl.setContentsMargins(0, 14, 0, 14)
        nl.setSpacing(2)
        group = QButtonGroup(self)
        for index, name in enumerate(("DASHBOARD", "PEOPLE", "SETTINGS")):
            button = QPushButton(name)
            button.setObjectName("nav")
            button.setCheckable(True)
            button.setChecked(index == 0)
            group.addButton(button, index)
            nl.addWidget(button)
        nl.addStretch(1)
        group.idClicked.connect(self._navigate)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(sidebar)
        body.addWidget(self.stack, 1)
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(header)
        outer.addLayout(body, 1)
        self.setCentralWidget(central)

        # ---- status bar with the (only) credit text, small and unobtrusive, bottom-right
        self.status_text = QLabel("")
        self.status_text.setObjectName("muted")
        self.statusBar().addWidget(self.status_text, 1)
        self.statusBar().setSizeGripEnabled(False)

        self._apply_display_settings()
        self.t_registered.set(db.count_persons())
        self._init_gpu_monitor()
        psutil.cpu_percent(None)
        self._monitor = QTimer(self)
        self._monitor.timeout.connect(self._update_status)
        self._monitor.start(1000)
        self._reload_gallery()
        self._start_engine()

    # ------------------------------------------------------------------ navigation / settings
    def _navigate(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        if index == 1:
            self.people_page.refresh()

    def _apply_display_settings(self) -> None:
        s = self.store.settings
        self.live.show_landmarks = s.show_landmarks
        self.live.show_scan = s.show_scan_animation

    def _on_settings_applied(self, restart: bool) -> None:
        self.pipeline.apply_settings(self.store.settings)
        self._apply_display_settings()
        if restart:
            self._stop_engine()
            self.pipeline = FacePipeline(self.store.settings)
            self._reload_gallery()
            self._start_engine()

    # ------------------------------------------------------------------ engine
    def _source(self) -> str:
        return self.source_override or self.store.settings.camera_source

    def _start_engine(self) -> None:
        if self.thread is not None:
            return
        self.live.clear()
        self.live.set_message("Loading AI models...")
        self.thread = ProcessingThread(self.pipeline, self._source(), self)
        self.thread.result_ready.connect(self._on_result)
        self.thread.registration_requested.connect(self._on_registration_requested)
        self.thread.status_changed.connect(self._on_engine_status)
        self.thread.models_loaded.connect(self._on_models_loaded)
        self.thread.failed.connect(self._on_engine_failed)
        self.thread.start()
        self.camera_btn.setText("Stop Camera")
        self._engine_state = "Starting"

    def _stop_engine(self) -> None:
        if self.thread is not None:
            self.thread.stop()
            self.thread.deleteLater()
            self.thread = None
        self._latest = None
        self.live.clear()
        self._announced.clear()
        self._engine_state = "Stopped"

    def _toggle_engine(self) -> None:
        if self.thread is None:
            self._start_engine()
        else:
            self._stop_engine()
            self.live.set_message("Camera stopped")
            self.camera_btn.setText("Start Camera")

    def _on_engine_status(self, text: str) -> None:
        self.status_text.setText(text)
        if self._latest is None:
            self.live.set_message(text)

    def _on_models_loaded(self, provider: str) -> None:
        name = gpu_name() if provider == "CUDA" else None
        self._ai_text = f"Active ({provider}{' - ' + name if name else ''})"
        self.status_text.setText("AI models loaded.")

    def _on_engine_failed(self, message: str) -> None:
        self._engine_state = "Error"
        self._ai_text = "Error"
        self.live.set_message("The AI engine could not be started.")
        QMessageBox.critical(self, "AI engine error", message)

    def _on_result(self, result: FrameResult) -> None:
        if self._latest is None:
            self.status_text.setText("")
        self._latest = result
        self.live.set_result(result)
        known = sum(1 for t in result.tracks if t.state == "known")
        unknown = sum(1 for t in result.tracks if t.state == "unknown")
        self.t_detected.set(len(result.tracks))
        self.t_known.set(known)
        self.t_unknown.set(unknown)
        seen = set()
        for t in result.tracks:
            seen.add(t.track_id)
            if t.state in ("known", "unknown") and self._announced.get(t.track_id) != (
                    t.person.person_id if t.person else "unknown"):
                self._announced[t.track_id] = t.person.person_id if t.person else "unknown"
                text = f"Known: {t.person.full_name}" if t.person else "Unknown face detected"
                self.events.insertItem(0, f"{time.strftime('%H:%M:%S')}  {text}")
                while self.events.count() > 60:
                    self.events.takeItem(self.events.count() - 1)
        for gone in [k for k in self._announced if k not in seen]:
            if len(self._announced) > 200:
                self._announced.pop(gone, None)

    # ------------------------------------------------------------------ people / registration
    def _reload_gallery(self) -> None:
        matrix, ids = self.db.load_all_embeddings()
        people = {p.person_id: PersonSummary(p.person_id, p.first_name, p.last_name, p.age, p.height_cm)
                  for p in self.db.list_persons()}
        self.pipeline.set_gallery(matrix, ids, people)
        self.t_registered.set(len(people))

    def _on_people_changed(self) -> None:
        self._reload_gallery()

    def _on_registration_requested(self, candidate: RegistrationCandidate) -> None:
        self._open_registration(candidate)

    def _manual_registration(self) -> None:
        if self._dialog_open:
            return
        candidate = self.pipeline.manual_candidate()
        if candidate is None:
            QMessageBox.information(self, "No unknown face",
                                    "No unknown face with a good-quality sample is visible right now.\n"
                                    "Face the camera in good lighting and try again.")
            return
        self._open_registration(candidate)

    def _open_registration(self, candidate: RegistrationCandidate) -> None:
        if self._dialog_open:
            self.pipeline.registration_finished(False, candidate.sample.embedding)
            return
        self._dialog_open = True
        try:
            outcome, person = run_registration_flow(self, self.db, self.pipeline.gallery, candidate.sample,
                                                    self.store.settings.recognition_threshold)
        finally:
            self._dialog_open = False
        saved = outcome in ("saved", "reference_added")
        self.pipeline.registration_finished(saved, candidate.sample.embedding)
        if saved and person is not None:
            self._reload_gallery()
            self.people_page.refresh()
            verb = "registered" if outcome == "saved" else "updated with a new reference photo"
            self.status_text.setText(f"{person.full_name} {verb}.")

    # ------------------------------------------------------------------ backup / restore
    def _backup(self) -> None:
        try:
            path = self.db.backup(keep=self.store.settings.backup_keep)
            QMessageBox.information(self, "Backup created", f"Backup saved to:\n{path}")
        except Exception as exc:
            log.exception("Backup failed")
            QMessageBox.critical(self, "Backup failed", str(exc))

    def _restore(self) -> None:
        file, _ = QFileDialog.getOpenFileName(self, "Select backup archive", str(self.db.backups_dir),
                                              "Backup archives (*.zip)")
        if not file:
            return
        answer = QMessageBox.warning(
            self, "Restore backup",
            "All current data will be replaced by the backup. A safety backup of the current data is created "
            "first.\nThe application restarts afterwards and you must sign in with the operator accounts "
            "of the backup.\n\nContinue?", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer != QMessageBox.Yes:
            return
        self._stop_engine()
        try:
            self.db.restore(Path(file))
        except Exception as exc:
            log.exception("Restore failed")
            QMessageBox.critical(self, "Restore failed", str(exc))
            self._start_engine()
            return
        QMessageBox.information(self, "Restore complete", "The backup was restored. The application restarts now.")
        QProcess.startDetached(sys.executable, sys.argv)
        self._closing_for_restore = True
        QApplication.quit()

    # ------------------------------------------------------------------ system monitor
    def _init_gpu_monitor(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._pynvml = pynvml
        except Exception:
            self._gpu_handle = None

    def _update_status(self) -> None:
        cam = self.thread.camera_status if self.thread else "stopped"
        self.camera_label.setText(f"Camera: {cam.capitalize()}")
        self.ai_label.setText(f"AI inference: {self._ai_text if self.thread else 'Stopped'}")
        if self.thread and self.thread.fps:
            self.fps_label.setText(f"FPS: {self.thread.fps:.0f}   |   Inference: {self.thread.inference_ms:.0f} ms")
        else:
            self.fps_label.setText("FPS: -")
        cpu = psutil.cpu_percent(None)
        mem = psutil.virtual_memory()
        self.cpu_row.set(cpu, f"{cpu:.0f}%")
        self.ram_row.set(mem.percent, f"{mem.used / 2**30:.1f} / {mem.total / 2**30:.1f} GB")
        if self._gpu_handle is not None:
            try:
                util = self._pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle).gpu
                self.gpu_row.set(util, f"{util}%")
            except Exception:
                self.gpu_row.set(None, "N/A")
        else:
            self.gpu_row.set(None, "N/A")

    def closeEvent(self, event) -> None:
        self._monitor.stop()
        self._stop_engine()
        self.db.audit("logout", self.db.operator or "")
        self.db.close()
        event.accept()
