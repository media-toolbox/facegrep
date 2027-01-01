"""Tests for the facegrep command-line interface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from click.testing import CliRunner

import facegrep.cli as cli_module
from facegrep import __version__
from facegrep.cli import cli


@dataclass
class FakeFace:
    """Detected face stub carrying a bounding box and embedding."""

    bbox: tuple[float, float, float, float]
    normed_embedding: np.ndarray


class FakeEngine:
    """Face engine stub returning fixed detections per path."""

    def __init__(self, detections) -> None:
        self.detections = detections

    def detect(self, path):
        return object(), self.detections.get(path, [])

    def embedding(self, face):
        return face.normed_embedding.astype(np.float32)


def _face(vector: list[float]) -> FakeFace:
    return FakeFace(
        bbox=(0.0, 0.0, 10.0, 10.0),
        normed_embedding=np.array(vector, dtype=np.float32),
    )


def test_version() -> None:
    """The CLI reports the package version."""
    result = CliRunner().invoke(cli, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.output


def test_help() -> None:
    """The CLI displays its description."""
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "Filter a folder of photos" in result.output


def test_missing_input_folder(tmp_path) -> None:
    """A missing input folder is rejected by click."""
    ref = tmp_path / "ref.jpg"
    ref.write_bytes(b"")

    result = CliRunner().invoke(
        cli,
        [
            "--ref",
            str(ref),
            "--input",
            str(tmp_path / "missing"),
            "--output",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_cli_filters_photos(tmp_path, monkeypatch) -> None:
    """The CLI loads references, scans photos, and copies matches."""
    ref_one = tmp_path / "ref1.jpg"
    ref_two = tmp_path / "ref2.jpg"
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    match = input_dir / "match.jpg"
    other = input_dir / "other.jpg"
    for path in (ref_one, ref_two, match, other):
        path.write_bytes(path.name.encode())

    engine = FakeEngine(
        {
            ref_one: [_face([1.0, 0.0])],
            ref_two: [_face([0.0, 1.0])],
            match: [_face([0.0, 1.0])],
            other: [_face([0.5, 0.5])],
        }
    )
    monkeypatch.setattr(cli_module, "InsightFaceEngine", lambda: engine)
    output_dir = tmp_path / "out"

    result = CliRunner().invoke(
        cli,
        [
            "--ref",
            str(ref_one),
            str(ref_two),
            "--input",
            str(input_dir),
            "--output",
            str(output_dir),
            "--threshold",
            "0.7",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "KEEP" in result.output
    assert "Done. Matched 1 / 2 image(s)" in result.output
    assert (output_dir / "match.jpg").exists()
    assert not (output_dir / "other.jpg").exists()
