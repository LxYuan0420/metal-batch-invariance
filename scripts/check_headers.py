"""Check that kernel source headers identify the license and recorded origin."""

from __future__ import annotations

import re
import sys
from pathlib import Path

_KERNEL_DIR = Path(__file__).resolve().parents[1] / "mbi" / "kernels"
_SOURCE_SUFFIXES = {".py", ".pyi", ".metal", ".h", ".hpp", ".c", ".cc", ".cpp", ".mm"}
_PY_HEADER = re.compile(r"(?:\s+|#[^\n]*)*")
_NATIVE_HEADER = re.compile(r"(?:\s+|//[^\n]*|/\*.*?\*/)*", re.DOTALL)
_FIELDS = ("SPDX-License-Identifier", "Provenance")


def missing_headers(directory: Path) -> list[str]:
    """Return a diagnostic for each source missing a nonempty comment field near the top."""
    errors = []
    for path in sorted(directory.rglob("*")):
        if path.suffix not in _SOURCE_SUFFIXES or not path.is_file():
            continue
        pattern = _PY_HEADER if path.suffix in {".py", ".pyi"} else _NATIVE_HEADER
        header = pattern.match(path.read_text(encoding="utf-8"))
        assert header is not None  # The empty prefix is also a valid match.
        for field in _FIELDS:
            if not re.search(
                rf"^[ \t]*(?:#|//|/\*|\*)?[ \t]*{field}:[ \t]*[^\s*/]", header.group(), re.M
            ):
                errors.append(f"{path.relative_to(directory)}: missing {field} header")
    return errors


if __name__ == "__main__":
    errors = missing_headers(_KERNEL_DIR)
    for error in errors:
        print(error, file=sys.stderr)
    sys.exit(bool(errors))
