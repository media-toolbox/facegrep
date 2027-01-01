"""InsightFace engine wrapper for face detection and embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np


class FaceEngine(Protocol):
    """Interface used by the filter for face detection and embeddings."""

    def detect(self, path: Path) -> tuple[object | None, list[Any]]:
        """Return the loaded image (or None) and detected faces."""
        ...

    def embedding(self, face: Any) -> np.ndarray:
        """Return the normalized embedding for a detected face."""
        ...


class InsightFaceEngine:
    """Lazy InsightFace engine using the CPU execution provider."""

    def __init__(self, model_name: str = "buffalo_l") -> None:
        self.model_name = model_name
        self._app: Any | None = None

    def _load(self) -> Any:
        if self._app is None:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(
                name=self.model_name,
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=0, det_size=(640, 640))
            self._app = app
        return self._app

    def detect(self, path: Path) -> tuple[object | None, list[Any]]:
        import cv2

        img = cv2.imread(str(path))
        if img is None:
            return None, []
        return img, self._load().get(img)

    def embedding(self, face: Any) -> np.ndarray:
        return face.normed_embedding.astype(np.float32)
