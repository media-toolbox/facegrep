"""Helpers for selecting images and scoring face matches."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def face_area(face: Any) -> float:
    """Return the bounding-box area of a detected face."""
    x1, y1, x2, y2 = face.bbox
    return float((x2 - x1) * (y2 - y1))


def iter_images(root: Path, recursive: bool) -> list[Path]:
    """Return sorted image files, optionally descending into subfolders."""
    entries = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        path
        for path in entries
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def unique_dest(dest: Path) -> Path:
    """Return dest or a numbered variant when the path already exists."""
    if not dest.exists():
        return dest
    stem, suffix, number = dest.stem, dest.suffix, 1
    while True:
        candidate = dest.with_name(f"{stem}_{number}{suffix}")
        if not candidate.exists():
            return candidate
        number += 1


def best_similarity(faces: Sequence[Any], references: Sequence[np.ndarray]) -> float:
    """Return the highest cosine similarity between any face and reference."""
    if not faces or not references:
        raise ValueError("faces and references must be non-empty")
    return max(
        float(np.dot(face.normed_embedding, reference))
        for face in faces
        for reference in references
    )
