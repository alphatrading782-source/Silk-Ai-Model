"""Face detection and identity embeddings (OpenCV YuNet + SFace).

No cloud, no heavyweight installs: two small ONNX files (~40 MB total) run on
CPU. The embedding is what lets the Studio reject an image whose face does not
match the character's reference photos.

Models are fetched once from the official OpenCV model zoo.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
DEFAULT_DIR = Path(os.environ.get("SILK_FACE_MODELS", "models/face"))


class IdentityUnavailable(RuntimeError):
    """Raised when OpenCV or the face models are not available."""


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "SILK-Canvas/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
        while True:
            chunk = response.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
    if tmp.stat().st_size < 10_000:
        tmp.unlink(missing_ok=True)
        raise IdentityUnavailable(f"downloaded model looks truncated: {url}")
    tmp.replace(target)


def ensure_models(model_dir: Path = DEFAULT_DIR, *, download: bool = True) -> Tuple[Path, Path]:
    detector = model_dir / "yunet.onnx"
    recognizer = model_dir / "sface.onnx"
    for path, url in ((detector, YUNET_URL), (recognizer, SFACE_URL)):
        if path.is_file() and path.stat().st_size > 10_000:
            continue
        if not download:
            raise IdentityUnavailable(f"missing face model: {path}")
        _download(url, path)
    return detector, recognizer


class FaceEncoder:
    """Detect the largest face, align it, and return a unit-length embedding."""

    def __init__(self, model_dir: Path = DEFAULT_DIR, *, download: bool = True) -> None:
        try:
            import cv2
        except Exception as exc:  # pragma: no cover - environment dependent
            raise IdentityUnavailable(
                "OpenCV is not installed; run: pip install opencv-contrib-python-headless"
            ) from exc
        self.cv2 = cv2
        detector_path, recognizer_path = ensure_models(model_dir, download=download)
        self.detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), 0.6, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _bgr(image: Image.Image) -> np.ndarray:
        rgb = np.asarray(image.convert("RGB"))
        return rgb[:, :, ::-1].copy()

    def faces(self, image: Image.Image) -> np.ndarray:
        bgr = self._bgr(image)
        height, width = bgr.shape[:2]
        self.detector.setInputSize((width, height))
        _, found = self.detector.detect(bgr)
        if found is None:
            return np.empty((0, 15), dtype=np.float32)
        return found

    def embed(self, image: Image.Image) -> Optional[np.ndarray]:
        found = self.faces(image)
        if len(found) == 0:
            return None
        largest = max(found, key=lambda f: float(f[2]) * float(f[3]))
        aligned = self.recognizer.alignCrop(self._bgr(image), largest)
        feature = self.recognizer.feature(aligned).astype(np.float32).reshape(-1)
        norm = float(np.linalg.norm(feature))
        if norm <= 0:
            return None
        return feature / norm

    def embedding_from_file(self, path: Path) -> Optional[np.ndarray]:
        with Image.open(path) as image:
            return self.embed(image)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two unit vectors (SFace: >0.5 same person)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def mean_embedding(vectors: List[np.ndarray]) -> Optional[np.ndarray]:
    usable = [v for v in vectors if v is not None]
    if not usable:
        return None
    mean = np.mean(np.stack(usable), axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= 0:
        return None
    return (mean / norm).astype(np.float32)
