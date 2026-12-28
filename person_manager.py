"""Person management page: browse, search, edit, manage reference photos and delete profiles."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QDoubleValidator, QIcon, QIntValidator
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
                               QPushButton, QVBoxLayout, QWidget)

from database import Database, DatabaseError, Person, ValidationError
from face_recognition import FaceGallery
from pipeline import FacePipeline
from registration import bgr_to_pixmap

log = logging.getLogger(__name__)


class FunctionWorker(QThread):
    """Runs a function off the GUI thread."""
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable, *args, parent=None) -> None:
        super().__init__(parent)
        self._fn, self._args = fn, args

    def run(self) -> None:
        try:
            self.succeeded.emit(self._fn(*self._args))
        except Exception as exc:
            log.exception("Background task failed")
            self.failed.emit(str(exc))


def read_image(path: str) -> Optional[np.ndarray]:
    """Read an image from a path that may contain non-ASCII characters."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


class PersonManagerWidget(QWidget):
    changed = Signal()   # emitted after any change that affects recognition

    def __init__(self, db: Database, pipeline_getter: Callable[[], FacePipeline],
                 frame_getter: Callable[[], Optional[np.ndarray]], parent=None) -> None:
        super().__init__(parent)
        self.db = db
        self._pipeline_getter = pipeline_getter
        self._frame_getter = frame_getter
        self._current: Optional[Person] = None
        self._workers: List[FunctionWorker] = []

        # ---- left column: search + list
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by first or last name...")
        self.search.textChanged.connect(self.refresh)
        self.people_list = QListWidget()
        self.people_list.currentItemChanged.connect(self._on_selected)
        self.count_label = QLabel("")
        self.count_label.setObjectName("muted")
        left = QVBoxLayout()
        title = QLabel("REGISTERED PEOPLE")
        title.setObjectName("cardTitle")
        left.addWidget(title)
        left.addWidget(self.search)
        left.addWidget(self.people_list, 1)
        left.addWidget(self.count_label)

        # ---- right column: details
        self.header = QLabel("Select a person")
        self.header.setObjectName("pageTitle")
        self.meta = QLabel("")
        self.meta.setObjectName("muted")
        self.photos = QListWidget()
        self.photos.setViewMode(QListWidget.IconMode)
        self.photos.setIconSize(QSize(110, 110))
        self.photos.setResizeMode(QListWidget.Adjust)
        self.photos.setMovement(QListWidget.Static)
        self.photos.setSelectionMode(QAbstractItemView.SingleSelection)
        self.photos.setFixedHeight(150)
        self.photos.setSpacing(6)

        self.first = QLineEdit()
        self.last = QLineEdit()
        self.age = QLineEdit()
        self.age.setValidator(QIntValidator(0, 999, self))
        self.height = QLineEdit()
        self.height.setValidator(QDoubleValidator(0.0, 999.9, 1, self))
        self.notes = QPlainTextEdit()
        self.notes.setFixedHeight(90)
        form = QFormLayout()
        form.addRow("First Name", self.first)
        form.addRow("Last Name", self.last)
        form.addRow("Age", self.age)
        form.addRow("Height (cm)", self.height)
        form.addRow("Notes", self.notes)
        self.message = QLabel("")
        self.message.setWordWrap(True)

        self.save_btn = QPushButton("Save Changes")
        self.save_btn.setObjectName("primary")
        self.save_btn.clicked.connect(self._save)
        self.add_files_btn = QPushButton("Add Photos...")
        self.add_files_btn.clicked.connect(self._add_from_files)
        self.add_cam_btn = QPushButton("Capture From Camera")
        self.add_cam_btn.clicked.connect(self._add_from_camera)
        self.remove_photo_btn = QPushButton("Remove Selected Photo")
        self.remove_photo_btn.clicked.connect(self._remove_photo)
        self.delete_btn = QPushButton("Delete Profile")
        self.delete_btn.setObjectName("danger")
        self.delete_btn.clicked.connect(self._delete)

        photo_buttons = QHBoxLayout()
        for b in (self.add_files_btn, self.add_cam_btn, self.remove_photo_btn):
            photo_buttons.addWidget(b)
        photo_buttons.addStretch(1)
        action_buttons = QHBoxLayout()
        action_buttons.addWidget(self.save_btn)
        action_buttons.addStretch(1)
        action_buttons.addWidget(self.delete_btn)

        card = QFrame()
        card.setObjectName("card")
        right = QVBoxLayout(card)
        right.setContentsMargins(20, 18, 20, 18)
        right.setSpacing(10)
        right.addWidget(self.header)
        right.addWidget(self.meta)
        photos_title = QLabel("REFERENCE PHOTOS")
        photos_title.setObjectName("cardTitle")
        right.addWidget(photos_title)
        right.addWidget(self.photos)
        right.addLayout(photo_buttons)
        details_title = QLabel("PROFILE INFORMATION")
        details_title.setObjectName("cardTitle")
        right.addWidget(details_title)
        right.addLayout(form)
        right.addWidget(self.message)
        right.addStretch(1)
        right.addLayout(action_buttons)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(300)
        root.addWidget(left_widget)
        root.addWidget(card, 1)
        self._set_detail_enabled(False)
        self.refresh()

    # ------------------------------------------------------------------ list handling
    def refresh(self, *_args, select_id: Optional[str] = None) -> None:
        keep = select_id or (self._current.person_id if self._current else None)
        people = self.db.list_persons(self.search.text())
        self.people_list.blockSignals(True)
        self.people_list.clear()
        target_row = -1
        for row, person in enumerate(people):
            item = QListWidgetItem(f"{person.last_name}, {person.first_name}\nAge {person.age}  |  "
                                   f"{person.sample_count} photo(s)")
            item.setData(Qt.UserRole, person.person_id)
            self.people_list.addItem(item)
            if person.person_id == keep:
                target_row = row
        self.people_list.blockSignals(False)
        self.count_label.setText(f"{len(people)} of {self.db.count_persons()} people shown")
        if target_row >= 0:
            self.people_list.setCurrentRow(target_row)
        else:
            self._show_person(None)

    def _on_selected(self, item: Optional[QListWidgetItem], _prev=None) -> None:
        self._show_person(self.db.get_person(item.data(Qt.UserRole)) if item else None)

    def _set_detail_enabled(self, enabled: bool) -> None:
        for w in (self.first, self.last, self.age, self.height, self.notes, self.save_btn, self.add_files_btn,
                  self.add_cam_btn, self.remove_photo_btn, self.delete_btn, self.photos):
            w.setEnabled(enabled)

    def _show_person(self, person: Optional[Person]) -> None:
        self._current = person
        self.message.setText("")
        self._set_detail_enabled(person is not None)
        self.photos.clear()
        if person is None:
            self.header.setText("Select a person")
            self.meta.setText("")
            for edit in (self.first, self.last, self.age, self.height):
                edit.clear()
            self.notes.clear()
            return
        self.header.setText(person.full_name)
        self.meta.setText(f"ID {person.short_id}   |   Registered {person.registered_at}   |   "
                          f"Updated {person.updated_at}")
        self.first.setText(person.first_name)
        self.last.setText(person.last_name)
        self.age.setText(str(person.age))
        self.height.setText(f"{person.height_cm:g}")
        self.notes.setPlainText(person.notes)
        for sample in self.db.get_samples(person.person_id):
            image = self.db.load_image(sample.image_path)
            icon = QIcon(bgr_to_pixmap(image, 110)) if image is not None else QIcon()
            item = QListWidgetItem(icon, "")
            item.setData(Qt.UserRole, sample.sample_id)
            item.setToolTip(f"Added {sample.created_at} (quality {sample.quality * 100:.0f}%)")
            self.photos.addItem(item)

    def _notify(self, text: str, error: bool = False) -> None:
        self.message.setObjectName("errorText" if error else "okText")
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)
        self.message.setText(text)

    # ------------------------------------------------------------------ actions
    def _save(self) -> None:
        if not self._current:
            return
        try:
            person = self.db.update_person(self._current.person_id, self.first.text(), self.last.text(),
                                           self.age.text(), self.height.text(), self.notes.toPlainText())
        except (ValidationError, DatabaseError) as exc:
            self._notify(str(exc), error=True)
            return
        self.changed.emit()
        self.refresh(select_id=person.person_id)
        self._notify("Changes saved.")

    def _delete(self) -> None:
        if not self._current:
            return
        answer = QMessageBox.warning(
            self, "Delete profile",
            f"Permanently delete {self._current.full_name} and all of their reference photos?\n"
            "This cannot be undone.", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer != QMessageBox.Yes:
            return
        try:
            self.db.delete_person(self._current.person_id)
        except Exception as exc:
            QMessageBox.critical(self, "Delete failed", str(exc))
            return
        self._current = None
        self.changed.emit()
        self.refresh()

    def _remove_photo(self) -> None:
        item = self.photos.currentItem()
        if not item or not self._current:
            self._notify("Select a photo first.", error=True)
            return
        if QMessageBox.question(self, "Remove photo", "Remove the selected reference photo?") != QMessageBox.Yes:
            return
        try:
            self.db.delete_sample(item.data(Qt.UserRole))
        except (ValidationError, DatabaseError) as exc:
            self._notify(str(exc), error=True)
            return
        self.changed.emit()
        self.refresh(select_id=self._current.person_id)

    def _run(self, fn, done, *args) -> None:
        worker = FunctionWorker(fn, *args, parent=self)
        self._workers.append(worker)
        for b in (self.add_files_btn, self.add_cam_btn):
            b.setEnabled(False)

        def finish() -> None:
            self._workers.remove(worker)
            for b in (self.add_files_btn, self.add_cam_btn):
                b.setEnabled(self._current is not None)
            worker.deleteLater()

        worker.succeeded.connect(done)
        worker.failed.connect(lambda msg: self._notify(f"Error: {msg}", error=True))
        worker.finished.connect(finish)
        self._notify("Analysing face(s)...")
        worker.start()

    def _add_from_files(self) -> None:
        if not self._current:
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Select reference photos", "",
                                                "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        if not files:
            return
        pipeline = self._pipeline_getter()

        def analyse():
            results = []
            for path in files:
                image = read_image(path)
                if image is None:
                    results.append((Path(path).name, None, "The file could not be read as an image."))
                    continue
                sample, message = pipeline.extract_face_sample(image, strict=True)
                results.append((Path(path).name, sample, message))
            return results

        self._run(analyse, lambda results: self._store_samples(results))

    def _add_from_camera(self) -> None:
        if not self._current:
            return
        frame = self._frame_getter()
        if frame is None:
            self._notify("The camera is not delivering frames.", error=True)
            return
        pipeline = self._pipeline_getter()
        snapshot = frame.copy()

        def analyse():
            sample, message = pipeline.extract_face_sample(snapshot, strict=True)
            return [("camera", sample, message)]

        self._run(analyse, lambda results: self._store_samples(results))

    def _store_samples(self, results) -> None:
        person = self._current
        if person is None:
            return
        pipeline = self._pipeline_getter()
        threshold = pipeline.settings.recognition_threshold
        added, problems = 0, []
        for name, sample, message in results:
            if sample is None:
                problems.append(f"{name}: {message}")
                continue
            other = pipeline.gallery.find_duplicate(sample.embedding, threshold, exclude=person.person_id)
            if other is not None:
                owner = self.db.get_person(other[0])
                problems.append(f"{name}: this face matches {owner.full_name if owner else 'another person'}.")
                continue
            own = pipeline.gallery.similarity_to_person(sample.embedding, person.person_id)
            if own is not None and own < 0.25:
                answer = QMessageBox.question(
                    self, "Different person?",
                    f"{name} does not look much like the existing photos of {person.full_name} "
                    f"(similarity {own * 100:.0f}%). Add it anyway?")
                if answer != QMessageBox.Yes:
                    continue
            try:
                self.db.add_sample(person.person_id, sample)
                added += 1
            except Exception as exc:
                problems.append(f"{name}: {exc}")
        if added:
            self.changed.emit()
            self.refresh(select_id=person.person_id)
        text = f"{added} photo(s) added." if added else ""
        if problems:
            text += (" " if text else "") + "Skipped: " + " | ".join(problems)
        self._notify(text or "Nothing was added.", error=bool(problems and not added))
