"""Check the original Apple Silicon measurements against both published baseline reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mbi.baseline_report import write_summary
from mbi.sweep_report import CellResult, _read_results
from scripts import result_sources

# Hash the raw measurements too. Timing and decoded text can change without moving a rate.
_EVIDENCE_SHA256 = "d9aea9ce1afadcea4ade438e802b25bc119cd172edf4116d257ca12d1d9a0e9f"


def evidence_digest(directory: Path, report: dict[str, Any]) -> str:
    """Hash the files named by the published summary, ignoring unrelated local artifacts."""
    files = {"raw/index.json"}
    files.update(f"raw/{key}.jsonl" for key in report["reference_only_cells"])
    for comparison in report["comparisons"]:
        for cell in comparison["cells"]:
            files.add(f"raw/{cell['manifest_hash']}.jsonl")
            files.add(f"raw/prompts/{cell['prompts_sha256']}.jsonl")
    for control in report["repeat_controls"]:
        files.add(control["source"])
        files.add(f"raw/prompts/{control['prompts_sha256']}.jsonl")

    digest = hashlib.sha256()
    for name in sorted(files):
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"expected a regular measurement file at {name}")
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256")
        if name.startswith("raw/prompts/") and checksum.hexdigest() != path.stem:
            raise ValueError(f"prompt checksum mismatch in {name}")
        digest.update(checksum.digest())
    return digest.hexdigest()


def verify(directory: Path) -> str:
    """Rebuild the original counts, score gaps, histograms and repeat controls on CPU."""
    published = result_sources.ROOT / "results/baseline-2027-01"
    report = result_sources.read_json(published / "summary.json")
    cells = result_sources.read_json(published / "sweep-report.json.gz")
    if evidence_digest(directory, report) != _EVIDENCE_SHA256:
        raise ValueError("raw evidence checksum mismatch. Use the original measurement files.")

    raw = directory / "raw"
    controls = [directory / entry["source"] for entry in report["repeat_controls"]]
    with TemporaryDirectory() as scratch:
        out = Path(scratch)
        write_summary(raw, out, controls)
        rebuilt = json.loads((out / "summary.json").read_bytes())
    if rebuilt != report:
        raise ValueError("workloads, runtime or repeat controls differ from summary.json")
    if _read_results(raw) != [CellResult.from_dict(row) for row in cells]:
        raise ValueError("per-cell statistics differ from sweep-report.json.gz")

    rows = rebuilt["comparisons"]
    total = sum(row["pairs"] for row in rows)
    identical = sum(row["identical_pairs"] for row in rows)
    scores = sum(row["identical_pairs_with_logprobs"] for row in rows)
    repeats = rebuilt["repeat_controls"]
    matched = sum(row["matches"] for row in repeats)
    trials = sum(row["trials"] for row in repeats)
    return (
        f"Verified {len(cells)} cells. {identical}/{total} sequences matched, "
        f"{scores} including scores. {matched}/{trials} whole-batch repeats matched."
    )


def main() -> None:
    """Verify a local measurement directory without loading model weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="measurement root containing raw/ and control")
    try:
        print(verify(parser.parse_args().directory))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Baseline verification failed. {exc}\n")


if __name__ == "__main__":
    main()
