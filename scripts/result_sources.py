"""Read archived measurements only after checking the recorded file digests."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def verify_source(path: Path) -> bytes:
    """Check raw bytes before decoding JSON or decompressing the archive."""
    content = path.read_bytes()
    manifest = (ROOT / "results/sources.sha256").read_text(encoding="utf-8")
    entry = f"{hashlib.sha256(content).hexdigest()}  {path.relative_to(ROOT)}"
    if entry not in manifest.splitlines():
        raise ValueError(f"no matching SHA-256 for {path.name}")
    return content


def read_json(path: Path) -> Any:
    """Read one plain or gzip-compressed measurement file."""
    content = verify_source(path)
    return json.loads(gzip.decompress(content) if path.suffix == ".gz" else content)
