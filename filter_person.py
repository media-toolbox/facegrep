#!/usr/bin/env python3
"""Filter a folder of photos down to those containing one specific person.

Give it 2-3 exemplar photos of the target person. It computes a face
embedding for the target from the exemplars, then scans the input folder
and copies (or moves) every photo in which a matching face is found.

Install:
    pip install insightface onnxruntime opencv-python numpy

Examples:
    # Copy matches into ./alice_trip
    python filter_person.py --ref alice1.jpg alice2.jpg --input ~/Pictures/trip --output ./alice_trip

    # Scan subfolders too, and be a bit stricter
    python filter_person.py --ref alice1.jpg alice2.jpg alice3.jpg \\
        --input ~/Pictures/trip --output ./alice_trip --recursive --threshold 0.5
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def detect_faces(app: FaceAnalysis, path: Path):
    """Return (image, faces) for a photo; image is None if unreadable."""
    img = cv2.imread(str(path))
    if img is None:
        return None, []
    return img, app.get(img)


def face_area(face) -> float:
    x1, y1, x2, y2 = face.bbox
    return float((x2 - x1) * (y2 - y1))


def iter_images(root: Path, recursive: bool):
    entries = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        p for p in entries if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def unique_dest(dest: Path) -> Path:
    """Avoid overwriting when two scanned files share a filename."""
    if not dest.exists():
        return dest
    stem, suffix, n = dest.stem, dest.suffix, 1
    while True:
        candidate = dest.with_name(f"{stem}_{n}{suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--ref", nargs="+", required=True, metavar="IMG",
        help="2-3 exemplar photos of the target person",
    )
    parser.add_argument("--input", required=True, type=Path, help="Folder of photos to filter")
    parser.add_argument("--output", required=True, type=Path, help="Folder for matching photos")
    parser.add_argument(
        "--threshold", type=float, default=0.42,
        help="Minimum cosine similarity to count as a match (default: %(default)s). "
             "Lower = more matches but more false positives.",
    )
    parser.add_argument("--move", action="store_true", help="Move matches instead of copying")
    parser.add_argument("--recursive", action="store_true", help="Also scan subfolders")
    args = parser.parse_args()

    if not args.input.is_dir():
        parser.error(f"Input folder not found: {args.input}")

    print("Loading face model (buffalo_l, downloads on first run)...")
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    # Build the target's reference embeddings from the exemplars.
    ref_embs = []
    for ref in args.ref:
        ref_path = Path(ref)
        _, faces = detect_faces(app, ref_path)
        if not faces:
            print(f"  ! No face found in exemplar {ref_path} - skipped", file=sys.stderr)
            continue
        if len(faces) > 1:
            print(f"  note: {ref_path} has {len(faces)} faces; using the largest one")
        # normed_embedding is L2-normalized, so dot product == cosine similarity
        ref_embs.append(max(faces, key=face_area).normed_embedding.astype(np.float32))

    if not ref_embs:
        print("Error: no detectable face in any exemplar photo.", file=sys.stderr)
        return 1

    print(f"Loaded {len(ref_embs)} exemplar embedding(s), threshold = {args.threshold}")

    args.output.mkdir(parents=True, exist_ok=True)
    images = iter_images(args.input, args.recursive)
    print(f"Scanning {len(images)} image(s) in {args.input} ...")

    kept, no_face, unreadable = [], [], []
    for path in images:
        img, faces = detect_faces(app, path)
        if img is None:
            unreadable.append(path)
            continue
        if not faces:
            no_face.append(path)
            continue

        best = max(
            float(np.dot(face.normed_embedding, ref))
            for face in faces
            for ref in ref_embs
        )
        if best >= args.threshold:
            dest = unique_dest(args.output / path.name)
            if args.move:
                shutil.move(str(path), dest)
            else:
                shutil.copy2(path, dest)
            kept.append((path, best))
            print(f"  KEEP  {best:.2f}  {path}")

    print()
    print(f"Done. Matched {len(kept)} / {len(images)} image(s) -> {args.output}")
    if no_face:
        print(f"  {len(no_face)} image(s) had no detectable face (not matched).")
    if unreadable:
        print(f"  {len(unreadable)} file(s) could not be read (unsupported/corrupt).")
    if kept:
        scores = [s for _, s in kept]
        print(f"  Match scores: min {min(scores):.2f}, max {max(scores):.2f}")
        print("  Tip: inspect the lowest-scoring matches; raise --threshold if they look wrong.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
