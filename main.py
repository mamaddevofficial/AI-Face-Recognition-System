"""Entry point of the AI Face Recognition System."""
from __future__ import annotations

import argparse
import logging
import sys
import traceback
from logging.handlers import RotatingFileHandler

from settings import APP_NAME, APP_VERSION, LOGS_DIR, SettingsStore, ensure_directories


def setup_logging() -> None:
    handler = RotatingFileHandler(LOGS_DIR / "app.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    if sys.stderr is not None:
        root.addHandler(logging.StreamHandler(sys.stderr))


def prepare_models() -> int:
    from inference import ModelError, download_models, models_available

    if models_available():
        print("AI models are already installed.")
        return 0
    print("Downloading the InsightFace model pack (about 280 MB) ...")
    last = {"pct": -10}

    def progress(done: int, total: int) -> None:
        pct = int(done * 100 / total) if total else 0
        if pct >= last["pct"] + 10:
            last["pct"] = pct
            print(f"  {pct}%")

    try:
        download_models(progress)
    except ModelError as exc:
        print(f"ERROR: {exc}")
        return 1
    print("AI models installed.")
    return 0


def diagnose() -> int:
    import platform

    import onnxruntime as ort

    from inference import gpu_name, models_available

    print(f"{APP_NAME} {APP_VERSION}")
    print(f"Python {platform.python_version()} on {platform.platform()}")
    print(f"ONNX Runtime {ort.__version__}, providers: {', '.join(ort.get_available_providers())}")
    print(f"NVIDIA GPU: {gpu_name() or 'not detected'}")
    print(f"AI models installed: {'yes' if models_available() else 'no'}")
    if models_available():
        from face_recognition import FaceEmbedder
        embedder = FaceEmbedder(SettingsStore().settings.provider_preference)
        print(f"Inference runs on: {embedder.provider}")
        if embedder.provider == "CPU" and "CUDAExecutionProvider" in ort.get_available_providers():
            print("NOTE: CUDA is installed but could not be activated; check the NVIDIA driver and CUDA/cuDNN libraries.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--prepare", action="store_true", help="download the AI models and exit")
    parser.add_argument("--diagnose", action="store_true", help="print hardware / provider information and exit")
    parser.add_argument("--source", help="camera index or video file (overrides the setting for this run)")
    args = parser.parse_args()

    ensure_directories()
    setup_logging()
    if args.prepare:
        return prepare_models()
    if args.diagnose:
        return diagnose()

    from PySide6.QtWidgets import QApplication, QMessageBox

    from database import Database
    from ui import STYLE, LoginDialog, MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(STYLE)

    def excepthook(kind, value, tb) -> None:
        logging.getLogger("main").critical("Unhandled exception", exc_info=(kind, value, tb))
        QMessageBox.critical(None, "Unexpected error", "".join(traceback.format_exception_only(kind, value)))

    sys.excepthook = excepthook

    try:
        db = Database()
    except Exception as exc:
        logging.getLogger("main").exception("Database could not be opened")
        QMessageBox.critical(None, "Database error", f"The database could not be opened:\n{exc}")
        return 1
    if not db.integrity_check():
        QMessageBox.warning(None, "Database warning",
                            "The database integrity check reported problems.\n"
                            "Consider restoring a backup from the Settings page.")
    store = SettingsStore()
    login = LoginDialog(db)
    if login.exec() != LoginDialog.Accepted:
        db.close()
        return 0
    if store.settings.auto_backup:
        age = db.latest_backup_age_hours()
        if db.count_persons() and (age is None or age > 24):
            try:
                db.backup(label="auto", keep=store.settings.backup_keep)
            except Exception:
                logging.getLogger("main").exception("Automatic backup failed")

    window = MainWindow(db, store, args.source)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
