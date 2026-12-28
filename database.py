"""SQLite persistence: persons, encrypted face samples, operators, backup and restore."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from cryptography.fernet import InvalidToken

from security import (AuthenticationError, DataVault, new_master_key, unwrap_master_key,
                      validate_password_strength, wrap_master_key)
from settings import APP_VERSION, BACKUPS_DIR, DB_PATH, FACE_IMAGES_DIR

log = logging.getLogger(__name__)

NAME_PATTERN = re.compile(r"^[^\W\d_]+(?:[ '\-.][^\W\d_]+)*\.?$", re.UNICODE)
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


class DatabaseError(Exception):
    pass


class ValidationError(ValueError):
    pass


@dataclass(frozen=True)
class Person:
    person_id: str
    first_name: str
    last_name: str
    age: int
    height_cm: float
    notes: str
    registered_at: str
    updated_at: str
    sample_count: int = 0

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"

    @property
    def short_id(self) -> str:
        return self.person_id[:8].upper()


@dataclass(frozen=True)
class SampleInfo:
    sample_id: int
    person_id: str
    image_path: str
    quality: float
    created_at: str


def validate_person_fields(first_name: Any, last_name: Any, age: Any, height_cm: Any,
                           notes: Any = "") -> dict:
    """Validate and normalise operator input. Raises :class:`ValidationError`."""
    first = " ".join(str(first_name or "").split())
    last = " ".join(str(last_name or "").split())
    for label, value in (("First name", first), ("Last name", last)):
        if not value:
            raise ValidationError(f"{label} is required.")
        if len(value) > 50 or not NAME_PATTERN.match(value):
            raise ValidationError(f"{label} may only contain letters, spaces, hyphens and apostrophes (max. 50).")
    try:
        age_value = int(str(age).strip())
    except (TypeError, ValueError):
        raise ValidationError("Age is required and must be a whole number.") from None
    if not 1 <= age_value <= 120:
        raise ValidationError("Age must be between 1 and 120.")
    try:
        height_value = round(float(str(height_cm).strip().replace(",", ".")), 1)
    except (TypeError, ValueError):
        raise ValidationError("Height is required and must be a number (cm).") from None
    if not 30 <= height_value <= 260:
        raise ValidationError("Height must be between 30 and 260 cm.")
    notes_value = str(notes or "").strip()
    if len(notes_value) > 1000:
        raise ValidationError("Notes may contain at most 1000 characters.")
    return {"first_name": first, "last_name": last, "age": age_value,
            "height_cm": height_value, "notes": notes_value}


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS operators (
    operator_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    kdf_salt BLOB NOT NULL, kdf_iterations INTEGER NOT NULL, wrapped_key BLOB NOT NULL,
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS persons (
    person_id TEXT PRIMARY KEY,
    first_name TEXT NOT NULL, last_name TEXT NOT NULL,
    age INTEGER NOT NULL CHECK (age BETWEEN 1 AND 120),
    height_cm REAL NOT NULL CHECK (height_cm BETWEEN 30 AND 260),
    notes TEXT NOT NULL DEFAULT '',
    registered_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS face_samples (
    sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    image_path TEXT NOT NULL, embedding BLOB NOT NULL,
    quality REAL NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_samples_person ON face_samples(person_id);
CREATE INDEX IF NOT EXISTS idx_persons_name ON persons(last_name, first_name);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
    operator TEXT, action TEXT NOT NULL, details TEXT);
"""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Database:
    def __init__(self, path: Path = DB_PATH, images_dir: Path = FACE_IMAGES_DIR,
                 backups_dir: Path = BACKUPS_DIR) -> None:
        self.path = Path(path)
        self.images_dir = Path(images_dir)
        self.backups_dir = Path(backups_dir)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.vault: Optional[DataVault] = None
        self._master_key: Optional[bytes] = None
        self.operator: Optional[str] = None
        self.conn: sqlite3.Connection
        self._connect()

    # ------------------------------------------------------------------ connection
    def _connect(self) -> None:
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA synchronous = FULL")
        self.conn.executescript(SCHEMA)
        self.conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', '1')")
        self.conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass

    def integrity_check(self) -> bool:
        with self._lock:
            return self.conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    # ------------------------------------------------------------------ operators
    def has_operators(self) -> bool:
        with self._lock:
            return self.conn.execute("SELECT COUNT(*) FROM operators").fetchone()[0] > 0

    @staticmethod
    def _check_credentials_format(username: str, password: str) -> None:
        if not USERNAME_PATTERN.match(username):
            raise ValidationError("The username must be 3-32 characters: letters, digits, '.', '_' or '-'.")
        problem = validate_password_strength(password)
        if problem:
            raise ValidationError(problem)

    def create_first_operator(self, username: str, password: str) -> None:
        if self.has_operators():
            raise DatabaseError("An operator account already exists.")
        self._check_credentials_format(username, password)
        master_key = new_master_key()
        self._store_operator(username, password, master_key)
        self._unlock(username, master_key)
        self.audit("operator_created", username)

    def _store_operator(self, username: str, password: str, master_key: bytes) -> None:
        salt, iterations, wrapped = wrap_master_key(master_key, password)
        try:
            with self._lock, self.conn:
                self.conn.execute(
                    "INSERT INTO operators(username, kdf_salt, kdf_iterations, wrapped_key, created_at) "
                    "VALUES (?, ?, ?, ?, ?)", (username, salt, iterations, wrapped, _now()))
        except sqlite3.IntegrityError:
            raise ValidationError("This username already exists.") from None

    def authenticate(self, username: str, password: str) -> None:
        with self._lock:
            row = self.conn.execute(
                "SELECT username, kdf_salt, kdf_iterations, wrapped_key FROM operators WHERE username = ?",
                (username.strip(),)).fetchone()
        if row is None:
            raise AuthenticationError("Invalid username or password.")
        master_key = unwrap_master_key(row["wrapped_key"], password, row["kdf_salt"], row["kdf_iterations"])
        self._unlock(row["username"], master_key)
        self.audit("login", row["username"])

    def _unlock(self, username: str, master_key: bytes) -> None:
        self._master_key = master_key
        self.vault = DataVault(master_key)
        self.operator = username

    def add_operator(self, username: str, password: str) -> None:
        self._require_unlocked()
        self._check_credentials_format(username, password)
        self._store_operator(username, password, self._master_key)  # type: ignore[arg-type]
        self.audit("operator_added", username)

    def change_password(self, old_password: str, new_password: str) -> None:
        self._require_unlocked()
        problem = validate_password_strength(new_password)
        if problem:
            raise ValidationError(problem)
        with self._lock:
            row = self.conn.execute("SELECT kdf_salt, kdf_iterations, wrapped_key FROM operators WHERE username = ?",
                                    (self.operator,)).fetchone()
        unwrap_master_key(row["wrapped_key"], old_password, row["kdf_salt"], row["kdf_iterations"])
        salt, iterations, wrapped = wrap_master_key(self._master_key, new_password)  # type: ignore[arg-type]
        with self._lock, self.conn:
            self.conn.execute("UPDATE operators SET kdf_salt=?, kdf_iterations=?, wrapped_key=? WHERE username=?",
                              (salt, iterations, wrapped, self.operator))
        self.audit("password_changed", self.operator or "")

    def list_operators(self) -> List[str]:
        with self._lock:
            return [r[0] for r in self.conn.execute("SELECT username FROM operators ORDER BY username")]

    def remove_operator(self, username: str) -> None:
        self._require_unlocked()
        if username.lower() == (self.operator or "").lower():
            raise ValidationError("You cannot remove the account you are signed in with.")
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM operators WHERE username = ?", (username,))
        self.audit("operator_removed", username)

    def _require_unlocked(self) -> None:
        if self.vault is None:
            raise DatabaseError("The database is locked. Please sign in first.")

    # ------------------------------------------------------------------ audit
    def audit(self, action: str, details: str = "") -> None:
        try:
            with self._lock, self.conn:
                self.conn.execute("INSERT INTO audit_log(timestamp, operator, action, details) VALUES (?,?,?,?)",
                                  (_now(), self.operator, action, details))
        except sqlite3.Error as exc:
            log.warning("Audit log write failed: %s", exc)

    # ------------------------------------------------------------------ images
    def _store_image(self, person_id: str, image: np.ndarray) -> str:
        ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise DatabaseError("The face image could not be encoded.")
        folder = self.images_dir / person_id
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{uuid.uuid4().hex}.enc"
        target.write_bytes(self.vault.encrypt(buffer.tobytes()))  # type: ignore[union-attr]
        return target.relative_to(self.images_dir).as_posix()

    def load_image(self, image_path: str) -> Optional[np.ndarray]:
        self._require_unlocked()
        try:
            data = self.vault.decrypt((self.images_dir / image_path).read_bytes())  # type: ignore[union-attr]
        except (OSError, InvalidToken) as exc:
            log.warning("Could not read face image %s: %s", image_path, exc)
            return None
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def _remove_files(self, paths: Sequence[str]) -> None:
        for rel in paths:
            try:
                (self.images_dir / rel).unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Could not delete %s: %s", rel, exc)

    # ------------------------------------------------------------------ persons
    @staticmethod
    def _person_from_row(row: sqlite3.Row) -> Person:
        return Person(row["person_id"], row["first_name"], row["last_name"], row["age"], row["height_cm"],
                      row["notes"], row["registered_at"], row["updated_at"],
                      row["sample_count"] if "sample_count" in row.keys() else 0)

    def add_person(self, first_name: str, last_name: str, age: Any, height_cm: Any, notes: str,
                   samples: Sequence[Any]) -> Person:
        """Create a person with at least one reference sample (objects with image/embedding/quality)."""
        self._require_unlocked()
        if not samples:
            raise ValidationError("At least one face sample is required.")
        data = validate_person_fields(first_name, last_name, age, height_cm, notes)
        person_id, now, written = uuid.uuid4().hex, _now(), []
        try:
            with self._lock, self.conn:
                self.conn.execute(
                    "INSERT INTO persons(person_id, first_name, last_name, age, height_cm, notes, registered_at, "
                    "updated_at) VALUES (?,?,?,?,?,?,?,?)",
                    (person_id, data["first_name"], data["last_name"], data["age"], data["height_cm"],
                     data["notes"], now, now))
                for sample in samples:
                    rel = self._store_image(person_id, sample.image)
                    written.append(rel)
                    self.conn.execute(
                        "INSERT INTO face_samples(person_id, image_path, embedding, quality, created_at) "
                        "VALUES (?,?,?,?,?)",
                        (person_id, rel, self.vault.encrypt_embedding(sample.embedding),  # type: ignore[union-attr]
                         float(sample.quality), now))
        except Exception:
            self._remove_files(written)
            shutil.rmtree(self.images_dir / person_id, ignore_errors=True)
            raise
        self.audit("person_registered", person_id)
        return self.get_person(person_id)  # type: ignore[return-value]

    def add_sample(self, person_id: str, sample: Any) -> int:
        self._require_unlocked()
        if self.get_person(person_id) is None:
            raise DatabaseError("The person no longer exists.")
        rel = self._store_image(person_id, sample.image)
        try:
            with self._lock, self.conn:
                cur = self.conn.execute(
                    "INSERT INTO face_samples(person_id, image_path, embedding, quality, created_at) "
                    "VALUES (?,?,?,?,?)",
                    (person_id, rel, self.vault.encrypt_embedding(sample.embedding),  # type: ignore[union-attr]
                     float(sample.quality), _now()))
                sample_id = int(cur.lastrowid)
        except Exception:
            self._remove_files([rel])
            raise
        self.audit("sample_added", person_id)
        return sample_id

    def delete_sample(self, sample_id: int) -> None:
        with self._lock:
            row = self.conn.execute("SELECT person_id, image_path FROM face_samples WHERE sample_id=?",
                                    (sample_id,)).fetchone()
            if row is None:
                return
            count = self.conn.execute("SELECT COUNT(*) FROM face_samples WHERE person_id=?",
                                      (row["person_id"],)).fetchone()[0]
            if count <= 1:
                raise ValidationError("A person must keep at least one reference photo.")
            with self.conn:
                self.conn.execute("DELETE FROM face_samples WHERE sample_id=?", (sample_id,))
        self._remove_files([row["image_path"]])
        self.audit("sample_deleted", row["person_id"])

    def update_person(self, person_id: str, first_name: str, last_name: str, age: Any, height_cm: Any,
                      notes: str) -> Person:
        data = validate_person_fields(first_name, last_name, age, height_cm, notes)
        with self._lock, self.conn:
            cur = self.conn.execute(
                "UPDATE persons SET first_name=?, last_name=?, age=?, height_cm=?, notes=?, updated_at=? "
                "WHERE person_id=?",
                (data["first_name"], data["last_name"], data["age"], data["height_cm"], data["notes"],
                 _now(), person_id))
            if cur.rowcount == 0:
                raise DatabaseError("The person no longer exists.")
        self.audit("person_updated", person_id)
        return self.get_person(person_id)  # type: ignore[return-value]

    def delete_person(self, person_id: str) -> None:
        """Delete a person transactionally; image files are removed only after the commit succeeded."""
        with self._lock:
            paths = [r[0] for r in self.conn.execute("SELECT image_path FROM face_samples WHERE person_id=?",
                                                     (person_id,))]
            with self.conn:
                self.conn.execute("DELETE FROM persons WHERE person_id=?", (person_id,))
        self._remove_files(paths)
        shutil.rmtree(self.images_dir / person_id, ignore_errors=True)
        self.audit("person_deleted", person_id)

    _PERSON_SELECT = ("SELECT p.*, (SELECT COUNT(*) FROM face_samples s WHERE s.person_id = p.person_id) "
                      "AS sample_count FROM persons p")

    def get_person(self, person_id: str) -> Optional[Person]:
        with self._lock:
            row = self.conn.execute(self._PERSON_SELECT + " WHERE p.person_id=?", (person_id,)).fetchone()
        return self._person_from_row(row) if row else None

    def list_persons(self, search: str = "") -> List[Person]:
        query, params = self._PERSON_SELECT, []
        text = search.strip()
        if text:
            escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            query += (" WHERE p.first_name LIKE ? ESCAPE '\\' OR p.last_name LIKE ? ESCAPE '\\' "
                      "OR (p.first_name || ' ' || p.last_name) LIKE ? ESCAPE '\\'")
            params = [f"%{escaped}%"] * 3
        query += " ORDER BY p.last_name COLLATE NOCASE, p.first_name COLLATE NOCASE"
        with self._lock:
            return [self._person_from_row(r) for r in self.conn.execute(query, params)]

    def count_persons(self) -> int:
        with self._lock:
            return self.conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]

    def find_by_name(self, first_name: str, last_name: str) -> List[Person]:
        with self._lock:
            rows = self.conn.execute(self._PERSON_SELECT + " WHERE p.first_name = ? COLLATE NOCASE "
                                     "AND p.last_name = ? COLLATE NOCASE", (first_name, last_name)).fetchall()
        return [self._person_from_row(r) for r in rows]

    def get_samples(self, person_id: str) -> List[SampleInfo]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM face_samples WHERE person_id=? ORDER BY sample_id",
                                     (person_id,)).fetchall()
        return [SampleInfo(r["sample_id"], r["person_id"], r["image_path"], r["quality"], r["created_at"])
                for r in rows]

    def load_all_embeddings(self) -> Tuple[np.ndarray, List[str]]:
        self._require_unlocked()
        with self._lock:
            rows = self.conn.execute("SELECT person_id, embedding FROM face_samples").fetchall()
        vectors, ids = [], []
        for row in rows:
            try:
                vector = self.vault.decrypt_embedding(row["embedding"])  # type: ignore[union-attr]
            except InvalidToken:
                log.error("Embedding of person %s could not be decrypted and was skipped.", row["person_id"])
                continue
            vectors.append(vector)
            ids.append(row["person_id"])
        matrix = np.vstack(vectors) if vectors else np.zeros((0, 512), np.float32)
        return matrix, ids

    # ------------------------------------------------------------------ backup / restore
    def backup(self, label: str = "backup", dest_dir: Optional[Path] = None, keep: int = 10) -> Path:
        dest = Path(dest_dir or self.backups_dir)
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_db = Path(tmp) / "faces.db"
            copy = sqlite3.connect(tmp_db)
            with self._lock:
                self.conn.backup(copy)
            copy.close()
            manifest = {"app_version": APP_VERSION, "created": _now(), "persons": self.count_persons()}
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.write(tmp_db, "faces.db")
                for file in self.images_dir.rglob("*.enc"):
                    archive.write(file, "face_images/" + file.relative_to(self.images_dir).as_posix())
                archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        self._prune_backups(dest, label, keep)
        self.audit("backup_created", target.name)
        return target

    @staticmethod
    def _prune_backups(directory: Path, label: str, keep: int) -> None:
        files = sorted(directory.glob(f"{label}_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[keep:]:
            try:
                old.unlink()
            except OSError:
                pass

    def latest_backup_age_hours(self) -> Optional[float]:
        files = list(self.backups_dir.glob("*.zip"))
        if not files:
            return None
        newest = max(f.stat().st_mtime for f in files)
        return (datetime.now().timestamp() - newest) / 3600.0

    def restore(self, zip_path: Path) -> None:
        """Replace the current database and images with the content of a backup archive.

        The restored database carries its own operator accounts and master key, so the
        application must be restarted and the operator must sign in again afterwards.
        """
        staging = Path(tempfile.mkdtemp(prefix="restore_", dir=self.path.parent))
        try:
            with zipfile.ZipFile(zip_path) as archive:
                names = archive.namelist()
                if "faces.db" not in names:
                    raise ValidationError("This archive is not a valid backup (faces.db is missing).")
                for name in names:
                    parts = Path(name).parts
                    if Path(name).is_absolute() or ".." in parts or (
                            name not in ("faces.db", "manifest.json") and parts[0] != "face_images"):
                        raise ValidationError("The backup archive contains unexpected entries.")
                archive.extractall(staging)
            probe = sqlite3.connect(staging / "faces.db")
            try:
                if probe.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValidationError("The backup database is corrupted.")
                tables = {r[0] for r in probe.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            finally:
                probe.close()
            if not {"persons", "face_samples", "operators"} <= tables:
                raise ValidationError("The backup database has an unknown structure.")
            self.backup(label="pre_restore", keep=5)
            with self._lock:
                self.conn.close()
                os.replace(staging / "faces.db", self.path)
                shutil.rmtree(self.images_dir, ignore_errors=True)
                restored = staging / "face_images"
                if restored.exists():
                    shutil.move(str(restored), str(self.images_dir))
                else:
                    self.images_dir.mkdir(parents=True, exist_ok=True)
                self._connect()
        except zipfile.BadZipFile:
            raise ValidationError("The selected file is not a valid backup archive.") from None
        finally:
            shutil.rmtree(staging, ignore_errors=True)
