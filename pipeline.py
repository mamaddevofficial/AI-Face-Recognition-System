"""Recognition pipeline: detection -> tracking -> landmarks -> quality -> embedding -> identity voting."""
from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from face_detection import FaceDetector, LandmarkDetector
from face_recognition import (FaceEmbedder, FaceGallery, FaceQuality, FaceSample, align_face,
                              assess_quality, crop_face, similarity_to_confidence)
from face_tracking import FaceTracker, Track
from inference import download_models, models_available
from settings import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PersonSummary:
    person_id: str
    first_name: str
    last_name: str
    age: int
    height_cm: float

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"


@dataclass
class TrackView:
    """Immutable-by-convention snapshot of a track for the GUI."""
    track_id: int
    bbox: np.ndarray
    kps: np.ndarray
    landmarks: Optional[np.ndarray]
    state: str                       # analyzing | known | unknown
    person: Optional[PersonSummary]
    confidence: float
    similarity: float
    quality_reason: str
    age_seconds: float


@dataclass
class FrameResult:
    frame: np.ndarray
    tracks: List[TrackView]
    frame_id: int
    inference_ms: float


@dataclass
class RegistrationCandidate:
    track_id: int
    sample: FaceSample


class FacePipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.detector: Optional[FaceDetector] = None
        self.landmarks: Optional[LandmarkDetector] = None
        self.embedder: Optional[FaceEmbedder] = None
        self.provider = "not loaded"
        self.gallery = FaceGallery()
        self.people: Dict[str, PersonSummary] = {}
        self.tracker = FaceTracker(vote_window=settings.vote_window)
        self.ready = False
        self._frame_index = 0
        self._reset_pending = False
        self._prompt_active = False
        self._cooldown_until = 0.0
        self._dismissed: List[Tuple[np.ndarray, float]] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ setup
    def load_models(self, status=None) -> None:
        def report(text: str) -> None:
            if status:
                status(text)

        if not models_available():
            report("Downloading AI models (first start only)...")
            last = {"pct": -1}

            def progress(done: int, total: int) -> None:
                pct = int(done * 100 / total) if total else 0
                if pct != last["pct"] and pct % 5 == 0:
                    last["pct"] = pct
                    report(f"Downloading AI models... {pct}%")

            download_models(progress)
        report("Loading AI models...")
        pref = self.settings.provider_preference
        self.detector = FaceDetector(pref)
        self.landmarks = LandmarkDetector(pref)
        self.embedder = FaceEmbedder(pref)
        providers = {self.detector.provider, self.landmarks.provider, self.embedder.provider}
        self.provider = "CUDA" if providers == {"CUDA"} else ("CPU" if providers == {"CPU"} else "MIXED")
        self.ready = True
        log.info("AI models loaded (provider: %s)", self.provider)

    def set_gallery(self, matrix: np.ndarray, person_ids: List[str], people: Dict[str, PersonSummary]) -> None:
        self.gallery.load(matrix, person_ids)
        self.people = dict(people)
        self._reset_pending = True

    def apply_settings(self, settings: Settings) -> None:
        self.settings = settings
        self.tracker.vote_window = settings.vote_window

    # ------------------------------------------------------------------ per-frame processing
    def process(self, frame: np.ndarray) -> Tuple[FrameResult, Optional[RegistrationCandidate]]:
        s = self.settings
        started = time.perf_counter()
        now = time.monotonic()
        self._frame_index += 1
        assert self.detector and self.landmarks and self.embedder

        if self._reset_pending:
            self._reset_pending = False
            for track in self.tracker.tracks:
                track.reset_identity()

        detected_now = (self._frame_index % max(1, s.detect_every_n_frames) == 0) or not self.tracker.tracks
        if detected_now:
            detections = self.detector.detect(frame, s.max_faces, s.detection_threshold, s.detection_size)
            self.tracker.update(detections, now)
        tracks = [t for t in self.tracker.tracks if t.missed <= 3]

        if detected_now:
            if s.show_landmarks:
                for t in tracks:
                    if t.missed == 0:
                        points = self.landmarks.predict(frame, t.raw_bbox)
                        if points is not None:
                            t.landmarks = points if t.landmarks is None else 0.6 * points + 0.4 * t.landmarks
            self._recognize(frame, tracks, now)

        candidate = self._registration_candidate(tracks, now)
        views = [self._view(t, now) for t in tracks]
        elapsed = (time.perf_counter() - started) * 1000.0
        return FrameResult(frame, views, self._frame_index, elapsed), candidate

    def _recognize(self, frame: np.ndarray, tracks: List[Track], now: float) -> None:
        s = self.settings
        due = []
        for t in tracks:
            if t.missed > 0:
                continue
            interval = {"known": s.reverify_seconds, "unknown": 0.5}.get(t.state, 0.0)
            if now - t.last_recognition >= interval:
                due.append(t)
        due.sort(key=lambda t: t.last_recognition)
        for t in due[: s.max_recognitions_per_frame]:
            t.last_recognition = now
            aligned = align_face(frame, t.raw_kps)
            if aligned is None:
                continue
            quality = assess_quality(aligned, t.raw_bbox, t.raw_kps, s)
            t.quality, t.quality_reason = quality, quality.reason
            if not quality.ok:
                continue
            embedding = self.embedder.embed(aligned)  # type: ignore[union-attr]
            match = self.gallery.match(embedding, s.recognition_threshold, s.recognition_margin)
            t.votes.append((match.person_id, match.similarity))
            self._resolve_identity(t, now)
            if t.state != "known" and quality.yaw <= s.registration_max_yaw:
                if t.best_sample is None or quality.score > t.best_sample.quality:
                    t.best_sample = FaceSample(crop_face(frame, t.raw_bbox), embedding, quality.score)

    def _resolve_identity(self, t: Track, now: float) -> None:
        s = self.settings
        votes = list(t.votes)
        if len(votes) < s.votes_required:
            return
        counts = Counter(pid for pid, _ in votes)
        latest = votes[-1][0]
        top, hits = max(counts.items(), key=lambda kv: (kv[1], kv[0] == latest))
        if hits < s.votes_required:
            return
        if top is None or top not in self.people:
            if t.state != "unknown":
                t.state, t.person_id, t.unknown_since = "unknown", None, now
            t.similarity = max(sim for _, sim in votes)
            t.confidence = 0.0
        else:
            sims = [sim for pid, sim in votes if pid == top]
            t.state, t.person_id = "known", top
            t.similarity = float(np.mean(sims))
            t.confidence = similarity_to_confidence(t.similarity, s.recognition_threshold)
            t.best_sample = None

    # ------------------------------------------------------------------ registration prompts
    def _recently_dismissed(self, embedding: np.ndarray, now: float) -> bool:
        self._dismissed = [(e, until) for e, until in self._dismissed if until > now]
        return any(float(e @ embedding) >= self.settings.recognition_threshold for e, _ in self._dismissed)

    def _registration_candidate(self, tracks: List[Track], now: float) -> Optional[RegistrationCandidate]:
        s = self.settings
        with self._lock:
            if not s.auto_registration_prompt or self._prompt_active or now < self._cooldown_until:
                return None
            for t in tracks:
                if (t.state == "unknown" and not t.prompted and t.missed == 0 and t.best_sample is not None
                        and now - t.unknown_since >= s.unknown_prompt_seconds):
                    t.prompted = True
                    if self._recently_dismissed(t.best_sample.embedding, now):
                        continue
                    self._prompt_active = True
                    return RegistrationCandidate(t.track_id, t.best_sample)
        return None

    def manual_candidate(self) -> Optional[RegistrationCandidate]:
        """Best sample of the largest unknown face currently in view (operator-initiated)."""
        unknown = [t for t in list(self.tracker.tracks)
                   if t.state == "unknown" and t.missed <= 3 and t.best_sample is not None]
        if not unknown:
            return None
        track = max(unknown, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]))
        with self._lock:
            self._prompt_active = True
        return RegistrationCandidate(track.track_id, track.best_sample)

    def registration_finished(self, saved: bool, embedding: Optional[np.ndarray] = None) -> None:
        now = time.monotonic()
        with self._lock:
            self._prompt_active = False
            self._cooldown_until = now + 3.0
            if not saved and embedding is not None:
                self._dismissed.append((embedding, now + self.settings.registration_cooldown_seconds))

    # ------------------------------------------------------------------ helpers
    def _view(self, t: Track, now: float) -> TrackView:
        person = self.people.get(t.person_id) if t.person_id else None
        return TrackView(t.track_id, t.bbox.copy(), t.kps.copy(),
                         None if t.landmarks is None else t.landmarks.copy(),
                         t.state if (t.state != "known" or person) else "analyzing", person,
                         t.confidence, t.similarity, t.quality_reason, now - t.created)

    def extract_face_sample(self, image: np.ndarray, strict: bool = True) -> Tuple[Optional[FaceSample], str]:
        """Find the main face in a still image and build a reference sample from it."""
        if not self.ready:
            return None, "The AI engine is still loading. Please try again in a moment."
        s = self.settings
        detections = self.detector.detect(image, 5, s.detection_threshold, max(s.detection_size, 640))  # type: ignore[union-attr]
        if not detections:
            return None, "No face was detected in this image."
        main = detections[0]
        area = lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])
        if len(detections) > 1 and area(detections[1]) > 0.5 * area(main):
            return None, "Several faces were found. Use an image that contains a single face."
        aligned = align_face(image, main.kps)
        if aligned is None:
            return None, "The face could not be aligned."
        quality = assess_quality(aligned, main.bbox, main.kps, s)
        if strict and not quality.ok:
            return None, f"Face rejected: {quality.reason}."
        embedding = self.embedder.embed(aligned)  # type: ignore[union-attr]
        return FaceSample(crop_face(image, main.bbox), embedding, quality.score), "OK"
