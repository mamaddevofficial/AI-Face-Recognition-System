"""Camera capture thread and the AI processing thread (both separate from the GUI thread)."""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from pipeline import FacePipeline

log = logging.getLogger(__name__)


class CameraStream(threading.Thread):
    """Continuously grabs frames and keeps only the newest one (no latency build-up)."""

    def __init__(self, source: str, width: int, height: int, fps: int) -> None:
        super().__init__(daemon=True, name="CameraStream")
        self.source, self.width, self.height, self.fps = str(source).strip(), width, height, fps
        self._condition = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._stop_event = threading.Event()
        self.status = "starting"
        self.resolution = (0, 0)

    def _open(self) -> Optional[cv2.VideoCapture]:
        if self.source.isdigit():
            index = int(self.source)
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
            for backend in backends:
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    cap.set(cv2.CAP_PROP_FPS, self.fps)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    return cap
                cap.release()
            return None
        cap = cv2.VideoCapture(self.source)
        return cap if cap.isOpened() else None

    def run(self) -> None:
        is_file = not self.source.isdigit()
        while not self._stop_event.is_set():
            cap = self._open()
            if cap is None:
                self.status = "disconnected"
                self._stop_event.wait(2.0)
                continue
            self.status = "connected"
            file_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0
            delay = 1.0 / file_fps if file_fps and file_fps < 120 else 1.0 / 30
            failures = 0
            while not self._stop_event.is_set():
                started = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # loop test videos
                        failures += 1
                        if failures > 3:
                            break
                        continue
                    failures += 1
                    if failures > 30:
                        break
                    time.sleep(0.01)
                    continue
                failures = 0
                with self._condition:
                    self._frame = frame
                    self._frame_id += 1
                    self.resolution = (frame.shape[1], frame.shape[0])
                    self._condition.notify_all()
                if is_file:
                    time.sleep(max(0.0, delay - (time.perf_counter() - started)))
            cap.release()
            self.status = "disconnected"
        self.status = "stopped"

    def read_latest(self, last_id: int, timeout: float = 0.5) -> Tuple[int, Optional[np.ndarray]]:
        with self._condition:
            if self._frame_id == last_id:
                self._condition.wait(timeout)
            if self._frame_id == last_id or self._frame is None:
                return last_id, None
            return self._frame_id, self._frame

    def stop(self) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        if self.is_alive():
            self.join(timeout=3.0)


class ProcessingThread(QThread):
    """Loads the AI models, then runs the recognition pipeline on the newest camera frame."""

    result_ready = Signal(object)            # FrameResult
    registration_requested = Signal(object)  # RegistrationCandidate
    status_changed = Signal(str)
    models_loaded = Signal(str)              # provider label
    failed = Signal(str)

    def __init__(self, pipeline: FacePipeline, source: str, parent=None) -> None:
        super().__init__(parent)
        self.pipeline = pipeline
        self.source = source
        self.camera: Optional[CameraStream] = None
        self._running = True
        self.fps = 0.0
        self.inference_ms = 0.0

    @property
    def camera_status(self) -> str:
        return self.camera.status if self.camera else "stopped"

    def run(self) -> None:
        s = self.pipeline.settings
        try:
            if not self.pipeline.ready:
                self.pipeline.load_models(self.status_changed.emit)
            self.models_loaded.emit(self.pipeline.provider)
        except Exception as exc:
            log.exception("Model loading failed")
            self.failed.emit(str(exc))
            return
        self.camera = CameraStream(self.source, s.camera_width, s.camera_height, s.camera_fps)
        self.camera.start()
        self.status_changed.emit("Connecting to camera...")
        last_id, last_time = 0, time.perf_counter()
        while self._running:
            last_id, frame = self.camera.read_latest(last_id)
            if frame is None:
                continue
            try:
                result, candidate = self.pipeline.process(frame)
            except Exception:
                log.exception("Frame processing error")
                time.sleep(0.05)
                continue
            now = time.perf_counter()
            instant = 1.0 / max(now - last_time, 1e-6)
            self.fps = instant if self.fps == 0 else 0.9 * self.fps + 0.1 * instant
            self.inference_ms = result.inference_ms if self.inference_ms == 0 else \
                0.9 * self.inference_ms + 0.1 * result.inference_ms
            last_time = now
            self.result_ready.emit(result)
            if candidate is not None:
                self.registration_requested.emit(candidate)
        self.camera.stop()

    def stop(self) -> None:
        self._running = False
        if self.camera:
            self.camera.stop()
        self.wait(5000)
