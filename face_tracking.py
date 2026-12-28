"""Lightweight multi-face tracker (IoU + centre-distance association with smoothing)."""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np

from face_detection import Detection


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


class Track:
    """State of one tracked face, including its identity votes."""

    def __init__(self, track_id: int, det: Detection, vote_window: int, now: float) -> None:
        self.track_id = track_id
        self.bbox = det.bbox.copy()          # smoothed (for display)
        self.kps = det.kps.copy()            # smoothed
        self.raw_bbox = det.bbox.copy()      # last raw detection (for recognition)
        self.raw_kps = det.kps.copy()
        self.score = det.score
        self.landmarks: Optional[np.ndarray] = None
        self.missed = 0
        self.created = now
        # identity
        self.state = "analyzing"             # analyzing | known | unknown
        self.person_id: Optional[str] = None
        self.similarity = 0.0
        self.confidence = 0.0
        self.votes: Deque[Tuple[Optional[str], float]] = deque(maxlen=vote_window)
        self.last_recognition = 0.0
        self.quality = None
        self.quality_reason = ""
        # registration support
        self.unknown_since = 0.0
        self.best_sample = None              # FaceSample with the best quality seen so far
        self.prompted = False

    def update(self, det: Detection, alpha: float) -> None:
        self.bbox = alpha * det.bbox + (1 - alpha) * self.bbox
        self.kps = alpha * det.kps + (1 - alpha) * self.kps
        self.raw_bbox, self.raw_kps, self.score = det.bbox.copy(), det.kps.copy(), det.score
        self.missed = 0

    def reset_identity(self) -> None:
        self.state, self.person_id, self.similarity, self.confidence = "analyzing", None, 0.0, 0.0
        self.votes.clear()
        self.best_sample, self.prompted = None, False


class FaceTracker:
    def __init__(self, vote_window: int = 6, iou_threshold: float = 0.25,
                 max_missed: int = 12, smoothing: float = 0.65) -> None:
        self.vote_window = vote_window
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.smoothing = smoothing
        self.tracks: List[Track] = []
        self._next_id = 1

    def _score(self, track: Track, det: Detection) -> float:
        overlap = iou(track.bbox, det.bbox)
        if overlap >= self.iou_threshold:
            return overlap
        size = max(track.bbox[2] - track.bbox[0], track.bbox[3] - track.bbox[1], 1.0)
        c1 = np.array([(track.bbox[0] + track.bbox[2]) / 2, (track.bbox[1] + track.bbox[3]) / 2])
        c2 = np.array([(det.bbox[0] + det.bbox[2]) / 2, (det.bbox[1] + det.bbox[3]) / 2])
        distance = float(np.linalg.norm(c1 - c2)) / size
        return 0.25 + (0.35 - distance) * 0.1 if distance < 0.35 else 0.0

    def update(self, detections: List[Detection], now: float) -> List[Track]:
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, det in enumerate(detections):
                score = self._score(track, det)
                if score > 0:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)
        used_tracks, used_dets = set(), set()
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            self.tracks[ti].update(detections[di], self.smoothing)
        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks:
                track.missed += 1
        for di, det in enumerate(detections):
            if di not in used_dets:
                self.tracks.append(Track(self._next_id, det, self.vote_window, now))
                self._next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return self.tracks
