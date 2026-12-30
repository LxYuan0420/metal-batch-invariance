"""Rebuild measured Markdown tables without replacing surrounding prose."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# Match whole Markdown tables, leaving surrounding explanations and commands intact.
_TABLE = re.compile(
    r"^(\|[^\n]+\|)[ \t]*\n(\|[-: |]+\|)[ \t]*\n(?:[ \t]*\|[^\n]*(?:\n|\Z))+",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Table:
    """Match all column labels unless a measured header is regenerated from a prefix."""

    columns: str
    body: Callable[[Path], list[str]]
    header: Callable[[Path], str] | None = None


def embedded(root: Path, path: Path, tables: tuple[Table, ...]) -> str:
    """Replace measured rows only. Reject a missing or ambiguous table."""
    pending = {t.columns: t for t in tables}

    def render(match: re.Match[str]) -> str:
        heading, separator = match.groups()
        # Three blank worksheets in the results README are author templates.
        if path == root / "README.md" and heading.startswith(("| Batch | Slot", "| Op |")):
            return match[0]
        columns = heading[2:-2]
        key = next((k for k, t in pending.items() if t.header and columns.startswith(k)), columns)
        if key not in pending:
            raise ValueError(f"{path}: unexpected table {heading}")
        table = pending.pop(key)
        if table.header is not None:
            heading = table.header(root)
            if heading.count("|") != separator.count("|"):
                separator = "| --- |" + " ---: |" * (heading.count("|") - 2)
        if heading.count("|") != separator.count("|"):
            raise ValueError(f"{path}: wrong column count for {heading}")
        return "\n".join([heading, separator, *table.body(root), ""])

    report = _TABLE.sub(render, path.read_text(encoding="utf-8"))
    if pending:
        raise ValueError(f"{path}: missing tables {', '.join(pending)}")
    return report
