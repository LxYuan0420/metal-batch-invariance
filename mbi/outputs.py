"""Validate CLI destinations and finish rendering before replacing existing files."""

from __future__ import annotations

import json
from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def same_path(left: Path, right: Path) -> bool:
    """Compare destinations, including existing hard links and symlinks."""
    return left.resolve() == right.resolve() or (
        left.exists() and right.exists() and left.samefile(right)
    )


def check_destinations(inputs: Sequence[Path], outputs: Sequence[Path]) -> None:
    """Inputs may repeat, but each output must have its own file."""
    check_output_files(outputs)
    seen = list(inputs)
    for path in outputs:
        if any(same_path(path, previous) for previous in seen):
            raise ValueError("input and output files must be distinct")
        seen.append(path)
    files = {path.resolve() for path in outputs}
    if any(files.intersection(path.parents) for path in files):
        raise ValueError("an output file cannot also be an output directory")


def check_output_files(outputs: Sequence[Path]) -> None:
    """Reject directories before opening a backend or touching the filesystem."""
    for path in outputs:
        if path.is_dir():
            raise ValueError(f"output path is a directory: {path}")
        if path.exists() and not path.is_file():
            raise ValueError(f"output path is not a regular file: {path}")


@contextmanager
def staged_outputs(outputs: Sequence[Path]) -> Generator[dict[Path, Path], None, None]:
    """Publish each output only after all requested files have rendered."""
    with ExitStack() as stack:
        directories: dict[tuple[int, int], Path] = {}
        staged = {}
        for path in outputs:
            parent = path.parent
            parent.mkdir(parents=True, exist_ok=True)
            info = parent.stat()
            key = info.st_dev, info.st_ino
            if key not in directories:
                directories[key] = Path(stack.enter_context(TemporaryDirectory(dir=parent)))
            staged[path] = directories[key] / path.name
        yield staged
        check_output_files(outputs)
        # New names can alias on case-insensitive volumes only after rendering.
        if len(outputs) > 1:
            check_destinations([], list(staged.values()))
        for path, temp_path in staged.items():
            if not temp_path.is_file():
                raise OSError(f"missing rendered output for {path}")
        for path, temp_path in staged.items():
            temp_path.replace(path)


def write_json(path: Path, payload: object) -> None:
    """Write a strict JSON document with a trailing newline."""
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def publish_json(path: Path, payload: object) -> None:
    """Replace a standalone document only after serialization succeeds."""
    with staged_outputs([path]) as staged:
        write_json(staged[path], payload)


def publish_summary(document: Path, markdown: str, payload: object) -> None:
    """Render a Markdown and JSON summary together before replacing either file."""
    table = document.with_suffix(".md")
    with staged_outputs([table, document]) as staged:
        staged[table].write_text(markdown, encoding="utf-8")
        write_json(staged[document], payload)


@contextmanager
def plot_import(feature: str) -> Generator[None, None, None]:
    """Report the optional plotting dependency before any output is written."""
    try:
        yield
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise ValueError(f"{feature} requires matplotlib (uv sync --group dev)") from exc
