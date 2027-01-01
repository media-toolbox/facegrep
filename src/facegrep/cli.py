"""Command-line interface for facegrep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .engine import InsightFaceEngine
from .filter import FilterError, PersonFilter
from .matcher import iter_images


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ref",
        nargs="+",
        required=True,
        metavar="IMG",
        help="2-3 exemplar photos of the target person",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Folder of photos to filter",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Folder for matching photos",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.42,
        help="Minimum cosine similarity to count as a match (default: %(default)s). "
        "Lower = more matches but more false positives.",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move matches instead of copying",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also scan subfolders",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the facegrep command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.input.is_dir():
        parser.error(f"Input folder not found: {args.input}")

    print("Loading face model (buffalo_l, downloads on first run)...")
    engine = InsightFaceEngine()
    face_filter = PersonFilter(
        engine,
        output_dir=args.output,
        threshold=args.threshold,
        move=args.move,
    )

    try:
        references = face_filter.load_references([Path(ref) for ref in args.ref])
    except FilterError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    for note in references.notes:
        print(f"  note: {note}")
    for warning in references.warnings:
        print(f"  ! {warning}", file=sys.stderr)

    print(
        f"Loaded {len(references.embeddings)} exemplar embedding(s), "
        f"threshold = {args.threshold}"
    )
    image_count = len(iter_images(args.input, args.recursive))
    print(f"Scanning {image_count} image(s) in {args.input} ...")

    report = face_filter.scan(
        args.input,
        references.embeddings,
        recursive=args.recursive,
    )
    for match in report.matches:
        print(f"  KEEP  {match.score:.2f}  {match.path}")

    print()
    print(f"Done. Matched {len(report.matches)} / {report.total} image(s) -> {args.output}")
    if report.no_face:
        print(
            f"  {len(report.no_face)} image(s) had no detectable face (not matched)."
        )
    if report.unreadable:
        print(
            f"  {len(report.unreadable)} file(s) could not be read "
            "(unsupported/corrupt)."
        )
    if report.matches:
        scores = [match.score for match in report.matches]
        print(f"  Match scores: min {min(scores):.2f}, max {max(scores):.2f}")
        print(
            "  Tip: inspect the lowest-scoring matches; "
            "raise --threshold if they look wrong."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
