"""ONNX Runtime helpers: model download and execution-provider selection (CUDA / CPU)."""
from __future__ import annotations

import logging
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

from settings import MODEL_PACK, MODEL_URL, MODELS_DIR

log = logging.getLogger(__name__)

# Only the three models the application needs are extracted from the InsightFace "buffalo_l" pack.
# (The pack also contains a gender/age estimator, which is deliberately NOT used: personal
# information is never guessed by the application.)
MODEL_FILES = {
    "detector": "det_10g.onnx",
    "landmarks": "2d106det.onnx",
    "recognition": "w600k_r50.onnx",
}


class ModelError(RuntimeError):
    """Raised when the AI models are missing or cannot be downloaded."""


def model_dir() -> Path:
    return MODELS_DIR / MODEL_PACK


def model_path(kind: str) -> Path:
    return model_dir() / MODEL_FILES[kind]


def models_available() -> bool:
    return all(model_path(k).is_file() and model_path(k).stat().st_size > 1_000_000 for k in MODEL_FILES)


def download_models(progress: Optional[Callable[[int, int], None]] = None) -> None:
    """Download the InsightFace model pack (about 280 MB) and extract the required models."""
    if models_available():
        return
    destination = model_dir()
    destination.mkdir(parents=True, exist_ok=True)
    part = MODELS_DIR / f"{MODEL_PACK}.zip.part"
    last_error: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as handle:
                total = int(response.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
            with zipfile.ZipFile(part) as archive:
                wanted = set(MODEL_FILES.values())
                for member in archive.namelist():
                    name = Path(member).name
                    if name in wanted:
                        with archive.open(member) as src, open(destination / name, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            last_error = None
            break
        except Exception as exc:  # network errors, corrupt archive, ...
            last_error = exc
            log.warning("Model download attempt %d failed: %s", attempt, exc)
            time.sleep(2 * attempt)
        finally:
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
    if last_error is not None or not models_available():
        raise ModelError(
            "The AI models could not be downloaded.\n"
            f"Please check your internet connection, or download\n{MODEL_URL}\n"
            f"and copy det_10g.onnx, 2d106det.onnx and w600k_r50.onnx into:\n{destination}\n"
            f"Details: {last_error}"
        )


_cuda_libs_loaded = False


def _preload_cuda_libraries(ort) -> None:
    """Make pip-installed CUDA/cuDNN DLLs visible to onnxruntime-gpu (onnxruntime >= 1.21)."""
    global _cuda_libs_loaded
    if _cuda_libs_loaded:
        return
    _cuda_libs_loaded = True
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            preload()
        except Exception as exc:
            log.info("CUDA library preload skipped: %s", exc)


def create_session(path: Path, preference: str = "auto"):
    """Create an inference session. Returns ``(session, provider_label)``.

    CUDA is only used when it is both available and actually activates; otherwise the CPU is used.
    """
    import onnxruntime as ort

    _preload_cuda_libraries(ort)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 4)))

    if preference in ("auto", "cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            session = ort.InferenceSession(
                str(path), options,
                providers=[("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}),
                           "CPUExecutionProvider"],
            )
            if session.get_providers()[0] == "CUDAExecutionProvider":
                return session, "CUDA"
            log.warning("CUDA provider did not activate for %s; falling back to CPU.", path.name)
        except Exception as exc:
            log.warning("CUDA initialisation failed (%s); falling back to CPU.", exc)
    elif preference == "cuda":
        log.warning("CUDA was requested but is not available in this onnxruntime build; using CPU.")

    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return session, "CPU"


def gpu_name() -> Optional[str]:
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        return None
