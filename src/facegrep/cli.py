"""Command-line interface for facegrep."""

from __future__ import annotations

from pathlib import Path

import click

from . import __version__
from .engine import InsightFaceEngine
from .filter import FilterError, PersonFilter
from .matcher import iter_images


@click.command()
@click.version_option(__version__, prog_name="facegrep")
@click.option(
    "--ref",
    "refs",
    multiple=True,
    required=True,
    metavar="IMG",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="2-3 exemplar photos of the target person.",
)
@click.argument(
    "extra_refs",
    nargs=-1,
    metavar="IMG",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--input",
    "input_dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Folder of photos to filter.",
)
@click.option(
    "--output",
    "output_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder for matching photos.",
)
@click.option(
    "--threshold",
    type=float,
    default=0.42,
    show_default=True,
    help="Minimum cosine similarity to count as a match. "
    "Lower = more matches but more false positives.",
)
@click.option(
    "--move",
    is_flag=True,
    help="Move matches instead of copying them.",
)
@click.option(
    "--recursive",
    is_flag=True,
    help="Also scan subfolders.",
)
def cli(
    refs: tuple[Path, ...],
    extra_refs: tuple[Path, ...],
    input_dir: Path,
    output_dir: Path,
    threshold: float,
    move: bool,
    recursive: bool,
) -> None:
    """Filter a folder of photos down to those containing one specific person.

    Give it 2-3 exemplar photos of the target person. It computes a face
    embedding for the target from the exemplars, then scans the input folder
    and copies (or moves) every photo in which a matching face is found.
    """
    # Accept both `--ref a b c` and repeated `--ref a --ref b` forms.
    ref_paths = (*refs, *extra_refs)

    click.echo("Loading face model (buffalo_l, downloads on first run)...")
    engine = InsightFaceEngine()
    face_filter = PersonFilter(
        engine,
        output_dir=output_dir,
        threshold=threshold,
        move=move,
    )

    try:
        references = face_filter.load_references(ref_paths)
    except FilterError as exc:
        raise click.ClickException(str(exc)) from exc
    for note in references.notes:
        click.echo(f"  note: {note}")
    for warning in references.warnings:
        click.echo(f"  ! {warning}", err=True)

    click.echo(
        f"Loaded {len(references.embeddings)} exemplar embedding(s), "
        f"threshold = {threshold}"
    )
    image_count = len(iter_images(input_dir, recursive))
    click.echo(f"Scanning {image_count} image(s) in {input_dir} ...")

    report = face_filter.scan(
        input_dir,
        references.embeddings,
        recursive=recursive,
    )
    for match in report.matches:
        click.echo(f"  KEEP  {match.score:.2f}  {match.path}")

    click.echo()
    click.echo(
        f"Done. Matched {len(report.matches)} / {report.total} image(s) "
        f"-> {output_dir}"
    )
    if report.no_face:
        click.echo(
            f"  {len(report.no_face)} image(s) had no detectable face "
            "(not matched)."
        )
    if report.unreadable:
        click.echo(
            f"  {len(report.unreadable)} file(s) could not be read "
            "(unsupported/corrupt)."
        )
    if report.matches:
        scores = [match.score for match in report.matches]
        click.echo(f"  Match scores: min {min(scores):.2f}, max {max(scores):.2f}")
        click.echo(
            "  Tip: inspect the lowest-scoring matches; "
            "raise --threshold if they look wrong."
        )


def main() -> None:
    """Run the facegrep command-line interface."""
    cli()
