"""New-person registration dialog and the registration workflow (validation, duplicate checks, saving)."""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QDoubleValidator, QImage, QIntValidator, QPixmap
from PySide6.QtWidgets import (QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from database import Database, DatabaseError, Person, ValidationError, validate_person_fields
from face_recognition import FaceGallery, FaceSample

log = logging.getLogger(__name__)


def bgr_to_pixmap(image: np.ndarray, max_size: int = 260) -> QPixmap:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    qimage = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimage).scaled(max_size, max_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class RegistrationDialog(QDialog):
    """Asks the operator for the person's details. Nothing is pre-filled or guessed."""

    def __init__(self, sample: FaceSample, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Register New Person")
        self.setModal(True)
        self.setMinimumWidth(620)
        self.data: dict = {}

        title = QLabel("UNKNOWN PERSON DETECTED")
        title.setObjectName("cardTitle")
        hint = QLabel("This face is not registered. Enter the person's details to save a new profile.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")

        photo = QLabel()
        photo.setPixmap(bgr_to_pixmap(sample.image, 240))
        photo.setAlignment(Qt.AlignCenter)
        photo.setFixedSize(256, 256)
        photo.setObjectName("photoFrame")

        self.first = QLineEdit()
        self.first.setMaxLength(50)
        self.last = QLineEdit()
        self.last.setMaxLength(50)
        self.age = QLineEdit()
        self.age.setValidator(QIntValidator(0, 999, self))
        self.age.setPlaceholderText("years")
        self.height = QLineEdit()
        self.height.setValidator(QDoubleValidator(0.0, 999.9, 1, self))
        self.height.setPlaceholderText("cm")
        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("Optional")
        self.notes.setFixedHeight(80)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.addRow("First Name *", self.first)
        form.addRow("Last Name *", self.last)
        form.addRow("Age *", self.age)
        form.addRow("Height (cm) *", self.height)
        form.addRow("Additional Notes", self.notes)

        self.error = QLabel("")
        self.error.setObjectName("errorText")
        self.error.setWordWrap(True)

        save = QPushButton("SAVE PERSON")
        save.setObjectName("primary")
        save.setDefault(True)
        save.clicked.connect(self._on_save)
        cancel = QPushButton("CANCEL")
        cancel.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(save)

        right = QVBoxLayout()
        right.addWidget(title)
        right.addWidget(hint)
        right.addLayout(form)
        right.addWidget(self.error)
        right.addStretch(1)
        right.addLayout(buttons)
        root = QHBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(20)
        root.addWidget(photo, 0, Qt.AlignTop)
        root.addLayout(right, 1)
        self.first.setFocus()

    def _on_save(self) -> None:
        try:
            self.data = validate_person_fields(self.first.text(), self.last.text(), self.age.text(),
                                               self.height.text(), self.notes.toPlainText())
        except ValidationError as exc:
            self.error.setText(str(exc))
            return
        self.accept()


def run_registration_flow(parent: QWidget, db: Database, gallery: FaceGallery, sample: FaceSample,
                          threshold: float) -> Tuple[str, Optional[Person]]:
    """Show the dialog and persist the result.

    Returns ``(outcome, person)`` where outcome is ``saved``, ``reference_added`` or ``cancelled``.
    """
    dialog = RegistrationDialog(sample, parent)
    while dialog.exec() == QDialog.Accepted:
        data = dialog.data

        duplicate = gallery.find_duplicate(sample.embedding, threshold)
        if duplicate is not None:
            existing = db.get_person(duplicate[0])
            if existing is not None:
                box = QMessageBox(parent)
                box.setIcon(QMessageBox.Warning)
                box.setWindowTitle("Possible duplicate")
                box.setText(f"This face looks like the registered person {existing.full_name} "
                            f"(similarity {duplicate[1] * 100:.0f}%).")
                box.setInformativeText("Do you want to add it as an additional reference photo of that person?")
                add_btn = box.addButton("Add as reference photo", QMessageBox.AcceptRole)
                new_btn = box.addButton("Register as new person", QMessageBox.DestructiveRole)
                box.addButton("Back", QMessageBox.RejectRole)
                box.exec()
                clicked = box.clickedButton()
                if clicked is add_btn:
                    db.add_sample(existing.person_id, sample)
                    return "reference_added", db.get_person(existing.person_id)
                if clicked is not new_btn:
                    continue

        same_name = db.find_by_name(data["first_name"], data["last_name"])
        if same_name:
            answer = QMessageBox.question(
                parent, "Name already registered",
                f"A person named {data['first_name']} {data['last_name']} is already registered.\n"
                "Register another person with the same name?")
            if answer != QMessageBox.Yes:
                continue
        try:
            person = db.add_person(data["first_name"], data["last_name"], data["age"], data["height_cm"],
                                   data["notes"], [sample])
        except (ValidationError, DatabaseError) as exc:
            QMessageBox.critical(parent, "Registration failed", str(exc))
            continue
        except Exception as exc:
            log.exception("Registration failed")
            QMessageBox.critical(parent, "Registration failed", f"Unexpected error: {exc}")
            continue
        return "saved", person
    return "cancelled", None
