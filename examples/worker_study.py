"""Run the worker study offline with a fake failure and two recorded Metal runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mbi.cli import main as mbi
from scripts.result_sources import ROOT, verify_source
from scripts.study_figure import answer_figure

_EXPECTED_CHANGES = "a6b9616109b969f00f4e20dec75758baabb0a2bb4e58c54d07ec1b0e727ca932"


def _command(*args: str | Path, expected: int = 0) -> None:
    status = mbi([str(arg) for arg in args])
    if status != expected:
        raise SystemExit(f"mbi {args[0]} returned {status}, expected {expected}")


def demonstrate(out: Path) -> None:
    """Exercise the public CLI, including its exit codes, without loading a model."""
    print("1. Inject a token change and check that the agreement gate catches it.")
    fake = out / "fake.jsonl"
    report = out / "report.md"
    _command(
        "run",
        "--backend",
        "fake",
        "--batch-sizes",
        "1,2",
        "--slots",
        "0",
        "--limit",
        "2",
        "--diverge-at",
        "1",
        "--out",
        fake,
    )
    _command("report", fake, "--report", report, "--require-identical", expected=3)

    print("\n2. Compare each recorded M2 Max worker against its own solo answers.")
    stock = ROOT / "results/acceptance/off.jsonl.gz"
    fixed = ROOT / "results/projection-schedules/tile32.jsonl.gz"
    for archive, expected in ((stock, 3), (fixed, 0)):
        verify_source(archive)
        print(archive.name)
        _command(
            "report", archive, "--report", report, "--require-identical-scores", expected=expected
        )

    print("\n3. Check whether the fixed worker preserved the stock answers.")
    data = out / "comparison.json"
    _command("compare", stock, fixed, "--report", report, "--json", data)
    changes = json.loads(data.read_text(encoding="utf-8"))["answer_changes"]
    for row in changes:
        print(
            f"Stock {'agreed' if row['reference_identical'] else 'differed'} on {row['n_pairs']}. "
            f"Fixed matched both {row['both']}, solo only {row['solo_only']}, "
            f"batch only {row['batch_only']}, neither {row['neither']}."
        )
    digest = hashlib.sha256(json.dumps(changes, sort_keys=True).encode()).hexdigest()
    print(f"Answer changes SHA-256  {digest}")
    if digest != _EXPECTED_CHANGES:
        raise SystemExit("The answer counts differ from the reviewed study. Inspect mbi compare.")
    figure = answer_figure(ROOT / "results").encode()
    if figure != (ROOT / "docs/research/answer-changes.svg").read_bytes():
        raise SystemExit("Figure 1 differs from the archives. Run make reproduce and inspect it.")
    print(f"Figure 1 SHA-256  {hashlib.sha256(figure).hexdigest()}")
    print("All three checks passed, including the two expected gate failures.")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        demonstrate(Path(directory))
