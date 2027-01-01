"""Tests for image selection and face matching helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from facegrep.matcher import (
    best_similarity,
    face_area,
    iter_images,
    unique_dest,
)


def test_iter_images_non_recursive(tmp_path) -> None:
    """Only image files in the top folder are returned in sorted order."""
    (tmp_path / "b.JPG").write_bytes(b"")
    (tmp_path / "a.png").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "c.jpg").write_bytes(b"")

    assert iter_images(tmp_path, recursive=False) == [
        tmp_path / "a.png",
        tmp_path / "b.JPG",
    ]


def test_iter_images_recursive(tmp_path) -> None:
    """Recursive scans include images from subfolders."""
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "a.png").write_bytes(b"")
    (nested / "c.webp").write_bytes(b"")

    assert iter_images(tmp_path, recursive=True) == [
        tmp_path / "a.png",
        nested / "c.webp",
    ]


def test_unique_dest_appends_counter(tmp_path) -> None:
    """Existing output files are never overwritten."""
    dest = tmp_path / "photo.jpg"
    dest.write_bytes(b"first")
    (tmp_path / "photo_1.jpg").write_bytes(b"second")

    assert unique_dest(dest) == tmp_path / "photo_2.jpg"


def test_face_area() -> None:
    """Face area is derived from the bounding box."""
    face = SimpleNamespace(bbox=(10, 20, 40, 60))

    assert face_area(face) == 30 * 40


def test_best_similarity() -> None:
    """Best similarity is the maximum over all faces and references."""
    faces = [
        SimpleNamespace(normed_embedding=np.array([1.0, 0.0], dtype=np.float32)),
        SimpleNamespace(normed_embedding=np.array([0.0, 1.0], dtype=np.float32)),
    ]
    references = [
        np.array([0.6, 0.8], dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
    ]

    assert best_similarity(faces, references) == pytest.approx(1.0)
    assert best_similarity(faces[:1], references[:1]) == pytest.approx(0.6)


def test_best_similarity_requires_faces_and_references() -> None:
    """Empty inputs are rejected instead of returning a misleading score."""
    face = SimpleNamespace(normed_embedding=np.array([1.0], dtype=np.float32))
    reference = np.array([1.0], dtype=np.float32)

    with pytest.raises(ValueError):
        best_similarity([], [reference])
    with pytest.raises(ValueError):
        best_similarity([face], [])
