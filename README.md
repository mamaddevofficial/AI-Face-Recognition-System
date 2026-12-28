# AI Face Recognition System

A Windows desktop application for real-time face detection, tracking and consent-based recognition of registered people. Built with Python, PySide6, OpenCV, ONNX Runtime and SQLite.

## Dashboard preview

![Dashboard in offline preview mode](dashboard-preview.png)

This edited preview combines a dashboard screenshot with a supplied portrait. It illustrates the interface and does not demonstrate a live recognition result. No personal records are included.

## Features

- Multi-face detection and tracking with quality filtering
- Embedding-based matching against locally registered reference samples
- Registration dialog for unknown faces and a searchable people list
- Local operator accounts and encryption of stored face images and embeddings
- Configurable CPU or CUDA inference, system status and backup/restore tools

## Getting started

### Requirements

- Windows with Python 3.11–3.13 and a webcam
- Internet access for dependencies and the initial model download
- Optional NVIDIA GPU and compatible driver for CUDA acceleration

### Installation

1. Download the source and extract it to a folder.
2. Run `install.bat`. Review the script first if you prefer to install dependencies manually. It creates a virtual environment, installs Python packages and downloads the configured InsightFace model pack.
3. Run `run.bat` to open the desktop application.

For manual setup, create a virtual environment, install `requirements.txt`, then run `python main.py --prepare` followed by `python main.py` using the environment's Python interpreter.

### First use

1. On the first launch, create a local operator account. Keep the password safe because it protects access to the encryption key.
2. Sign in with that operator account on subsequent launches. No online account is required for application login.
3. Connect a webcam and select the correct camera in Settings if needed. Start the camera from the dashboard.
4. With the person's informed consent, have them face the camera. When an unknown face remains visible and passes the quality checks, the registration dialog can open automatically if enabled in Settings.
5. Enter the person's details and select **SAVE PERSON**. You can also use **REGISTER UNKNOWN FACE** on the dashboard.
6. Open **People** to review records and manage reference samples. Subsequent matches appear on the live dashboard when the configured thresholds are met.

A video file can also be used with `python main.py --source path\to\video.mp4`.

## Source and privacy

The repository contains application source, installation scripts and tests. It excludes local databases, face datasets, logs, backups, virtual environments, executable builds and model weights. The dashboard preview includes a supplied portrait. The application stores profile details locally in SQLite. Face images and embeddings are encrypted using the operator-protected key. Review the source and installation scripts before running them.

Recognition can produce false matches. Obtain informed consent, protect local storage and review applicable privacy requirements. Check the terms for the downloaded InsightFace models before use, particularly for commercial purposes. Model weights are not distributed here.

## Project layout

- `main.py` — application entry point and diagnostics
- `ui.py` — desktop interface
- `camera.py`, `pipeline.py` — capture and processing
- `face_detection.py`, `face_tracking.py`, `face_recognition.py` — vision components
- `database.py`, `security.py` — local storage and encryption
- `tests/` — automated core checks

## Testing

Run `python -m unittest discover -s tests -v` inside the configured environment. Model-dependent tests may be skipped when weights are unavailable.

For a Persian walkthrough, see [راهنمای فارسی](GUIDE-FA.md).
