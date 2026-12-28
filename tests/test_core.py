"""Automated checks for the non-GUI core. Run:  python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database import Database, ValidationError, validate_person_fields  # noqa: E402
from face_detection import Detection  # noqa: E402
from face_recognition import FaceGallery, similarity_to_confidence  # noqa: E402
from face_tracking import FaceTracker  # noqa: E402
from inference import models_available  # noqa: E402
from security import AuthenticationError  # noqa: E402
from settings import Settings, SettingsStore  # noqa: E402


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


class Sample:
    def __init__(self, seed: int) -> None:
        self.image = np.full((60, 60, 3), seed * 20 % 255, np.uint8)
        self.embedding = unit(seed)
        self.quality = 0.9


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.db = Database(self.dir / "f.db", self.dir / "img", self.dir / "bk")
        self.db.create_first_operator("admin", "secret123")

    def reopen(self) -> Database:
        self.db.close()
        return Database(self.dir / "f.db", self.dir / "img", self.dir / "bk")

    def test_persistence_and_authentication(self):
        person = self.db.add_person("John", "Smith", 24, 180, "note", [Sample(1), Sample(2)])
        self.assertEqual(person.sample_count, 2)
        db = self.reopen()
        with self.assertRaises(AuthenticationError):
            db.authenticate("admin", "wrong-pass1")
        db.authenticate("admin", "secret123")
        matrix, ids = db.load_all_embeddings()
        self.assertEqual(matrix.shape, (2, 512))
        self.assertTrue(np.allclose(matrix[0], unit(1)))
        self.assertEqual(db.list_persons("smi")[0].full_name, "John Smith")
        self.assertIsNotNone(db.load_image(db.get_samples(person.person_id)[0].image_path))

    def test_biometric_data_is_encrypted_on_disk(self):
        person = self.db.add_person("Ann", "Lee", 30, 165, "", [Sample(3)])
        raw = (self.dir / "img" / self.db.get_samples(person.person_id)[0].image_path).read_bytes()
        self.assertNotIn(b"JFIF", raw)

    def test_backup_restore_and_delete(self):
        person = self.db.add_person("Ann", "Lee", 30, 165, "", [Sample(3)])
        backup = self.db.backup()
        self.db.delete_person(person.person_id)
        self.assertEqual(self.db.count_persons(), 0)
        self.assertFalse(list((self.dir / "img").rglob("*.enc")))
        self.db.restore(backup)
        self.assertEqual(self.db.count_persons(), 1)
        self.assertTrue(self.db.integrity_check())

    def test_last_sample_cannot_be_deleted(self):
        person = self.db.add_person("Ann", "Lee", 30, 165, "", [Sample(3)])
        with self.assertRaises(ValidationError):
            self.db.delete_sample(self.db.get_samples(person.person_id)[0].sample_id)

    def test_validation(self):
        for bad in [("", "x", 20, 170), ("A", "B", 0, 170), ("A", "B", 20, 5), ("A1", "B", 20, 170),
                    ("A", "B", "abc", 170)]:
            with self.assertRaises(ValidationError):
                validate_person_fields(*bad)
        self.assertEqual(validate_person_fields("Anne-Marie", "O'Neil", "31", "170,5")["height_cm"], 170.5)


class RecognitionLogicTests(unittest.TestCase):
    def test_gallery_threshold_and_margin(self):
        gallery = FaceGallery()
        gallery.load(np.stack([unit(1), unit(2), unit(1)]), ["a", "b", "a"])
        self.assertEqual(gallery.match(unit(1), 0.42, 0.04).person_id, "a")
        self.assertIsNone(gallery.match(unit(99), 0.42, 0.04).person_id)
        self.assertIsNone(FaceGallery().match(unit(1), 0.42, 0.04).person_id)

    def test_confidence_scale(self):
        self.assertAlmostEqual(similarity_to_confidence(0.42, 0.42), 50.0, places=3)
        self.assertLessEqual(similarity_to_confidence(0.99, 0.42), 99.0)

    def test_tracker_keeps_ids(self):
        tracker = FaceTracker()
        kps = np.zeros((5, 2), np.float32)
        a = Detection(np.array([100, 100, 200, 200], np.float32), kps, 0.9)
        b = Detection(np.array([110, 104, 210, 204], np.float32), kps, 0.9)
        first = tracker.update([a], 0.0)[0].track_id
        self.assertEqual(tracker.update([b], 0.1)[0].track_id, first)
        far = Detection(np.array([500, 500, 600, 600], np.float32), kps, 0.9)
        self.assertEqual(len(tracker.update([b, far], 0.2)), 2)

    def test_settings_sanitize(self):
        s = Settings(recognition_threshold=5, vote_window=3, votes_required=9, provider_preference="x").sanitize()
        self.assertLessEqual(s.recognition_threshold, 0.85)
        self.assertLessEqual(s.votes_required, s.vote_window)
        self.assertEqual(s.provider_preference, "auto")
        path = Path(tempfile.mkdtemp()) / "s.json"
        store = SettingsStore(path)
        store.settings.recognition_threshold = 0.5
        store.save()
        self.assertAlmostEqual(SettingsStore(path).settings.recognition_threshold, 0.5)


@unittest.skipUnless(models_available(), "AI models are not installed")
class ModelTests(unittest.TestCase):
    def test_embeddings_are_stable_for_the_same_face(self):
        import cv2
        from face_detection import FaceDetector
        from face_recognition import FaceEmbedder, align_face
        sample = Path(__file__).parent / "sample.jpg"
        if not sample.exists():
            self.skipTest("tests/sample.jpg (a photo containing a face) is not present")
        image = cv2.imread(str(sample))
        det = FaceDetector().detect(image)
        self.assertTrue(det)
        embedder = FaceEmbedder()
        e1 = embedder.embed(align_face(image, det[0].kps))
        e2 = embedder.embed(align_face(cv2.GaussianBlur(image, (3, 3), 0), det[0].kps))
        self.assertGreater(float(e1 @ e2), 0.8)


if __name__ == "__main__":
    unittest.main()
