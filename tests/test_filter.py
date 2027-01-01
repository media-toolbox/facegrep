"""Tests for reference loading and folder filtering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from facegrep.filter import FilterError, PersonFilter


@dataclass
class FakeFace:
    """Detected face stub carrying a bounding box and embedding."""

    bbox: tuple[float, float, float, float]
    normed_embedding: np.ndarray


class FakeEngine:
    """Face engine stub backed by a path-to-detections mapping."""

    def __init__(self, detections) -> None:
        self.detections = detections

    def detect(self, path):
        value = self.detections.get(path, [])
        if value is None:
            return None, []
        return object(), value

    def embedding(self, face):
        return face.normed_embedding.astype(np.float32)


def _face(vector: list[float], area: float = 100.0) -> FakeFace:
    side = area**0.5
    return FakeFace(
        bbox=(0.0, 0.0, side, side),
        normed_embedding=np.array(vector, dtype=np.float32),
    )


def test_load_references_uses_largest_face_and_reports_notes(tmp_path) -> None:
    """Multiple faces use the largest one; missing faces produce warnings."""
    good_ref = tmp_path / "good.jpg"
    large = _face([1.0, 0.0], area=400.0)
    small = _face([0.0, 1.0], area=100.0)
    empty_ref = tmp_path / "empty.jpg"
    engine = FakeEngine({good_ref: [small, large], empty_ref: []})
    scan = PersonFilter(engine, output_dir=tmp_path / "out")

    references = scan.load_references([empty_ref, good_ref])

    assert len(references.embeddings) == 1
    assert np.array_equal(references.embeddings[0], large.normed_embedding)
    assert references.notes == [
        f"{good_ref} has 2 faces; using the largest one"
    ]
    assert references.warnings == [
        f"No face found in exemplar {empty_ref} - skipped"
    ]


def test_load_references_fails_without_any_face(tmp_path) -> None:
    """No face in any exemplar raises a FilterError."""
    ref = tmp_path / "empty.jpg"
    scan = PersonFilter(FakeEngine({ref: []}), output_dir=tmp_path / "out")

    with pytest.raises(FilterError):
        scan.load_references([ref])


def test_scan_copies_matches_and_collects_failures(tmp_path) -> None:
    """Matching photos are copied; unreadable and faceless files are reported."""
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    match = input_dir / "match.jpg"
    nonmatch = input_dir / "nonmatch.jpg"
    no_face = input_dir / "noface.jpg"
    broken = input_dir / "broken.jpg"
    for path in (match, nonmatch, no_face, broken):
        path.write_bytes(path.name.encode())
    (input_dir / "ignored.txt").write_text("not an image")

    engine = FakeEngine(
        {
            match: [_face([1.0, 0.0])],
            nonmatch: [_face([0.0, 1.0])],
            no_face: [],
            broken: None,
        }
    )
    output_dir = tmp_path / "out"
    scan = PersonFilter(engine, output_dir=output_dir, threshold=0.42)
    references = [np.array([1.0, 0.0], dtype=np.float32)]

    report = scan.scan(input_dir, references)

    assert report.total == 4
    assert len(report.matches) == 1
    assert report.matches[0].path == match
    assert report.matches[0].score == pytest.approx(1.0)
    assert report.no_face == [no_face]
    assert report.unreadable == [broken]
    assert (output_dir / "match.jpg").read_bytes() == b"match.jpg"
    assert not (output_dir / "nonmatch.jpg").exists()


def test_scan_moves_and_avoids_name_collisions(tmp_path) -> None:
    """Move mode removes sources and numbered suffixes prevent overwrites."""
    input_dir = tmp_path / "in"
    first_dir = input_dir / "first"
    second_dir = input_dir / "second"
    first_dir.mkdir(parents=True)
    second_dir.mkdir(parents=True)
    first = first_dir / "photo.jpg"
    second = second_dir / "photo.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    engine = FakeEngine({first: [_face([1.0])], second: [_face([1.0])]})
    output_dir = tmp_path / "out"
    scan = PersonFilter(engine, output_dir=output_dir, move=True)
    references = [np.array([1.0], dtype=np.float32)]

    report = scan.scan(input_dir, references, recursive=True)

    assert len(report.matches) == 2
    assert not first.exists()
    assert not second.exists()
    assert (output_dir / "photo.jpg").read_bytes() == b"first"
    assert (output_dir / "photo_1.jpg").read_bytes() == b"second"
