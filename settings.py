"""Application constants, filesystem layout and user-configurable settings."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

APP_NAME = "AI Face Recognition System"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"
FACE_IMAGES_DIR = BASE_DIR / "face_images"
ASSETS_DIR = BASE_DIR / "assets"
LOGS_DIR = BASE_DIR / "logs"
BACKUPS_DIR = BASE_DIR / "backups"

DB_PATH = DATABASE_DIR / "faces.db"
SETTINGS_PATH = DATABASE_DIR / "settings.json"

MODEL_PACK = "buffalo_l"
MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

log = logging.getLogger(__name__)


def ensure_directories() -> None:
    for directory in (MODELS_DIR, DATABASE_DIR, FACE_IMAGES_DIR, ASSETS_DIR, LOGS_DIR, BACKUPS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    # Camera
    camera_source: str = "0"          # camera index ("0", "1", ...) or a video file path
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    # AI engine
    provider_preference: str = "auto"  # auto | cuda | cpu
    detection_size: int = 640
    detection_threshold: float = 0.5
    detect_every_n_frames: int = 1
    max_faces: int = 8
    max_recognitions_per_frame: int = 2
    # Recognition
    recognition_threshold: float = 0.42   # cosine similarity
    recognition_margin: float = 0.04      # required gap to the second best person
    vote_window: int = 6
    votes_required: int = 3
    reverify_seconds: float = 3.0
    # Quality filtering
    min_face_pixels: int = 70
    min_sharpness: float = 25.0
    min_brightness: float = 40.0
    max_brightness: float = 230.0
    max_yaw: float = 0.50
    registration_max_yaw: float = 0.30
    # Registration
    auto_registration_prompt: bool = True
    unknown_prompt_seconds: float = 2.0
    registration_cooldown_seconds: float = 45.0
    # Display
    show_landmarks: bool = True
    show_scan_animation: bool = True
    # Maintenance
    auto_backup: bool = True
    backup_keep: int = 10

    def sanitize(self) -> "Settings":
        """Clamp every value into a safe range and repair invalid types."""
        defaults = Settings.__dataclass_fields__
        for f in fields(self):
            value = getattr(self, f.name)
            default = defaults[f.name].default
            try:
                if isinstance(default, bool):
                    value = bool(value)
                elif isinstance(default, int):
                    value = int(value)
                elif isinstance(default, float):
                    value = float(value)
                else:
                    value = str(value)
            except (TypeError, ValueError):
                value = default
            if f.name in _RANGES:
                lo, hi = _RANGES[f.name]
                value = type(default)(min(max(value, lo), hi))
            setattr(self, f.name, value)
        if self.provider_preference not in ("auto", "cuda", "cpu"):
            self.provider_preference = "auto"
        if not str(self.camera_source).strip():
            self.camera_source = "0"
        self.votes_required = min(self.votes_required, self.vote_window)
        self.max_brightness = max(self.max_brightness, self.min_brightness + 20)
        return self


_RANGES = {
    "camera_width": (320, 3840), "camera_height": (240, 2160), "camera_fps": (5, 120),
    "detection_size": (320, 1280), "detection_threshold": (0.2, 0.95),
    "detect_every_n_frames": (1, 10), "max_faces": (1, 30), "max_recognitions_per_frame": (1, 10),
    "recognition_threshold": (0.15, 0.85), "recognition_margin": (0.0, 0.3),
    "vote_window": (1, 15), "votes_required": (1, 15), "reverify_seconds": (0.5, 60.0),
    "min_face_pixels": (20, 400), "min_sharpness": (0.0, 500.0),
    "min_brightness": (0.0, 120.0), "max_brightness": (120.0, 255.0),
    "max_yaw": (0.1, 1.5), "registration_max_yaw": (0.05, 1.0),
    "unknown_prompt_seconds": (0.5, 60.0), "registration_cooldown_seconds": (0.0, 3600.0),
    "backup_keep": (1, 200),
}


class SettingsStore:
    """Loads and persists :class:`Settings` as JSON."""

    def __init__(self, path: Path = SETTINGS_PATH) -> None:
        self.path = Path(path)
        self.settings = Settings()
        self.load()

    def load(self) -> Settings:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                known = {f.name for f in fields(Settings)}
                self.settings = Settings(**{k: v for k, v in data.items() if k in known}).sanitize()
            except (OSError, ValueError, TypeError) as exc:
                log.warning("Could not read settings (%s). Using defaults.", exc)
                self.settings = Settings()
        return self.settings

    def save(self) -> None:
        self.settings.sanitize()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(asdict(self.settings), handle, indent=2)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def reset(self) -> Settings:
        self.settings = Settings()
        self.save()
        return self.settings
