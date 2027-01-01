"""Core reference loading and folder filtering workflow."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .engine import FaceEngine
from .matcher import best_similarity, face_area, iter_images, unique_dest


class FilterError(Exception):
    """Raised when filtering cannot proceed."""


@dataclass(frozen=True)
class ReferenceSet:
    """Reference embeddings and human-readable diagnostics."""

    embeddings: list[np.ndarray]
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Match:
    """A matched photo and its similarity score."""

    path: Path
    score: float


@dataclass(frozen=True)
class ScanReport:
    """Outcome of scanning an input folder."""

    total: int
    matches: list[Match]
    no_face: list[Path]
    unreadable: list[Path]


class PersonFilter:
    """Match reference face embeddings against photos in a folder."""

    def __init__(
        self,
        engine: FaceEngine,
        output_dir: Path,
        threshold: float = 0.42,
        move: bool = False,
    ) -> None:
        self.engine = engine
        self.output_dir = output_dir
        self.threshold = threshold
        self.move = move

    def load_references(self, refs: Sequence[Path]) -> ReferenceSet:
        """Build reference embeddings from exemplar photos."""
        result = ReferenceSet(embeddings=[])
        for ref_path in refs:
            _, faces = self.engine.detect(ref_path)
            if not faces:
                result.warnings.append(
                    f"No face found in exemplar {ref_path} - skipped"
                )
                continue
            if len(faces) > 1:
                result.notes.append(
                    f"{ref_path} has {len(faces)} faces; using the largest one"
                )
            largest = max(faces, key=face_area)
            result.embeddings.append(self.engine.embedding(largest))
        if not result.embeddings:
            raise FilterError("no detectable face in any exemplar photo.")
        return result

    def scan(
        self,
        input_dir: Path,
        references: Sequence[np.ndarray],
        recursive: bool = False,
    ) -> ScanReport:
        """Copy or move matching photos from input_dir into output_dir."""
        if not references:
            raise FilterError("no reference embeddings available.")
        images = iter_images(input_dir, recursive)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        matches: list[Match] = []
        no_face: list[Path] = []
        unreadable: list[Path] = []
        for path in images:
            img, faces = self.engine.detect(path)
            if img is None:
                unreadable.append(path)
                continue
            if not faces:
                no_face.append(path)
                continue
            score = best_similarity(faces, references)
            if score >= self.threshold:
                dest = unique_dest(self.output_dir / path.name)
                if self.move:
                    shutil.move(str(path), dest)
                else:
                    shutil.copy2(path, dest)
                matches.append(Match(path=path, score=score))
        return ScanReport(
            total=len(images),
            matches=matches,
            no_face=no_face,
            unreadable=unreadable,
        )
