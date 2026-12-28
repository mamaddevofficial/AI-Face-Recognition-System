"""Face alignment, quality assessment, ArcFace embeddings and gallery matching."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from inference import create_session, model_path
from settings import Settings

log = logging.getLogger(__name__)

EMBEDDING_SIZE = 512

# Canonical 5-point template used by ArcFace for 112x112 aligned faces.
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


@dataclass
class FaceSample:
    """A face image and its embedding, ready to be stored as a reference."""
    image: np.ndarray       # BGR crop of the face (with margin)
    embedding: np.ndarray   # (512,) L2-normalised
    quality: float          # 0..1


@dataclass
class FaceQuality:
    ok: bool
    score: float
    sharpness: float
    brightness: float
    yaw: float
    face_pixels: float
    reason: str


@dataclass
class MatchResult:
    person_id: Optional[str]    # None when no registered person is accepted
    similarity: float           # best cosine similarity (even when rejected)
    best_person_id: Optional[str]
    runner_up: float
    ambiguous: bool


def align_face(frame: np.ndarray, kps: np.ndarray, size: int = 112) -> Optional[np.ndarray]:
    matrix, _ = cv2.estimateAffinePartial2D(np.asarray(kps, dtype=np.float32), ARCFACE_TEMPLATE,
                                            method=cv2.LMEDS)
    if matrix is None:
        return None
    return cv2.warpAffine(frame, matrix, (size, size), borderValue=0.0)


def estimate_yaw(kps: np.ndarray) -> float:
    """Horizontal head-turn proxy: 0 is frontal, about +-0.5 is a strong turn."""
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_distance = float(np.linalg.norm(right_eye - left_eye)) + 1e-6
    return float((nose[0] - (left_eye[0] + right_eye[0]) / 2.0) / eye_distance)


def assess_quality(aligned: np.ndarray, bbox: np.ndarray, kps: np.ndarray, settings: Settings) -> FaceQuality:
    face_pixels = float(min(bbox[2] - bbox[0], bbox[3] - bbox[1]))
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    yaw = abs(estimate_yaw(kps))

    reason = ""
    if face_pixels < settings.min_face_pixels:
        reason = "Face too small - move closer"
    elif sharpness < settings.min_sharpness:
        reason = "Image too blurry"
    elif brightness < settings.min_brightness:
        reason = "Too dark"
    elif brightness > settings.max_brightness:
        reason = "Too bright"
    elif yaw > settings.max_yaw:
        reason = "Face turned away"

    score = (0.35 * min(1.0, sharpness / (4.0 * max(settings.min_sharpness, 1.0)))
             + 0.25 * min(1.0, face_pixels / (2.5 * settings.min_face_pixels))
             + 0.25 * max(0.0, 1.0 - yaw / max(settings.max_yaw, 1e-3))
             + 0.15 * (1.0 - min(1.0, abs(brightness - 128.0) / 128.0)))
    return FaceQuality(reason == "", float(score), sharpness, brightness, yaw, face_pixels, reason)


def crop_face(frame: np.ndarray, bbox: np.ndarray, margin: float = 0.45) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    box_w, box_h = x2 - x1, y2 - y1
    left = max(0, int(x1 - box_w * margin))
    top = max(0, int(y1 - box_h * margin))
    right = min(width, int(x2 + box_w * margin))
    bottom = min(height, int(y2 + box_h * margin))
    return frame[top:bottom, left:right].copy()


class FaceEmbedder:
    """ArcFace (ResNet-50, WebFace600K) embedding extractor from the InsightFace buffalo_l pack."""

    def __init__(self, preference: str = "auto") -> None:
        self.session, self.provider = create_session(model_path("recognition"), preference)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def embed(self, aligned: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        vector = self.session.run(self.output_names, {self.input_name: blob})[0][0].astype(np.float32)
        return vector / (np.linalg.norm(vector) + 1e-9)


def similarity_to_confidence(similarity: float, threshold: float) -> float:
    """Map a cosine similarity to a 0-99 % display scale.

    The recognition threshold is shown as 50 %; a similarity of 0.78 or more is shown as 99 %.
    """
    if similarity < threshold:
        return 100.0 * 0.5 * max(similarity, 0.0) / max(threshold, 1e-6)
    span = max(0.78 - threshold, 1e-3)
    return 100.0 * min(0.99, 0.5 + 0.5 * (similarity - threshold) / span)


class FaceGallery:
    """Thread-safe store of reference embeddings with cosine-similarity matching."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._matrix = np.zeros((0, EMBEDDING_SIZE), dtype=np.float32)
        self._groups: Dict[str, np.ndarray] = {}

    def load(self, matrix: np.ndarray, person_ids: Sequence[str]) -> None:
        matrix = np.asarray(matrix, dtype=np.float32).reshape(-1, EMBEDDING_SIZE)
        if len(matrix):
            matrix = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)
        groups: Dict[str, List[int]] = {}
        for index, pid in enumerate(person_ids):
            groups.setdefault(pid, []).append(index)
        with self._lock:
            self._matrix = matrix
            self._groups = {pid: np.array(idx) for pid, idx in groups.items()}

    @property
    def person_count(self) -> int:
        return len(self._groups)

    @property
    def sample_count(self) -> int:
        return len(self._matrix)

    def _scores(self, embedding: np.ndarray) -> List[Tuple[str, float]]:
        with self._lock:
            matrix, groups = self._matrix, self._groups
            if not len(matrix):
                return []
            sims = matrix @ embedding
            scored = [(pid, float(sims[idx].max())) for pid, idx in groups.items()]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def match(self, embedding: np.ndarray, threshold: float, margin: float) -> MatchResult:
        scored = self._scores(embedding)
        if not scored:
            return MatchResult(None, 0.0, None, 0.0, False)
        best_id, best = scored[0]
        runner_up = scored[1][1] if len(scored) > 1 else -1.0
        if best < threshold:
            return MatchResult(None, best, best_id, runner_up, False)
        if len(scored) > 1 and best - runner_up < margin:
            return MatchResult(None, best, best_id, runner_up, True)
        return MatchResult(best_id, best, best_id, runner_up, False)

    def find_duplicate(self, embedding: np.ndarray, threshold: float,
                       exclude: Optional[str] = None) -> Optional[Tuple[str, float]]:
        for pid, sim in self._scores(embedding):
            if pid != exclude and sim >= threshold:
                return pid, sim
        return None

    def similarity_to_person(self, embedding: np.ndarray, person_id: str) -> Optional[float]:
        for pid, sim in self._scores(embedding):
            if pid == person_id:
                return sim
        return None
