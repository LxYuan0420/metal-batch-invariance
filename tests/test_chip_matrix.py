"""Check logical-word encoding and the cross-chip measurement artifact."""

import hashlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from examples import chip_matrix
from examples.chip_matrix import _digest, main, probes
from mbi.metal_probe import metal_status
from mbi.microbench.paired import measure_group
from scripts.result_sources import ROOT, read_json

_REFERENCE = ROOT / "results/chip-matrix/m2-max.json"


def test_digest_preserves_signed_zero_and_logical_word_order() -> None:
    row = np.array([-0.0, 7.0, 1.0], dtype=">f2")[::2]
    table = np.array([1], dtype=">i4")
    expected = bytes.fromhex("0080 003c 01000000")
    assert _digest(row, table) == hashlib.sha256(expected).hexdigest()


def test_compare_chip_capture_versions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    new = read_json(_REFERENCE)
    v2_data: dict[str, Any] = {
        **new,
        "schema_version": 2,
        "probes": [r for r in new["probes"] if not r["op"].startswith("q4.")],
    }
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(v2_data))
    main(["--compare", str(_REFERENCE), str(legacy)])
    assert "q4.solo_qmm missing in B (v2)" in " ".join(capsys.readouterr().out.split())
    with pytest.raises(ValueError, match=r"q4\.stock requires slots"):
        probes({**v2_data, "schema_version": 3})
    for row in new["probes"]:
        if row["op"] == "q4.solo_qmm":
            row["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="native solo reference"):
        probes(new)

    canonical = [r for r in v2_data["probes"] if r["op"] == "paged_decode.canonical"]
    old = {
        **v2_data,
        "schema_version": 1,
        "probes": [r for r in v2_data["probes"] if r not in canonical],
    }
    with pytest.raises(ValueError, match="canonical requires slots"):
        probes({**old, "schema_version": 2})
    with pytest.raises(ValueError, match="unexpected operator"):
        probes({**v2_data, "schema_version": 1})

    v1, v2 = tmp_path / "v1.json", legacy
    v1.write_text(json.dumps(old))
    for left, right, missing in ((v1, v2, "A"), (v2, v1, "B")):
        main(["--compare", str(left), str(right)])
        output = " ".join(capsys.readouterr().out.split())
        assert "paged_decode.fixed same same / same / same" in output
        assert f"paged_decode.canonical missing in {missing} (v1)" in output
    main(["--compare", str(v2), str(v2)])
    assert "paged_decode.canonical same same / same / same" in " ".join(
        capsys.readouterr().out.split()
    )
    for row in canonical:
        row["input_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="input digests differ"):
        probes(v2_data)


def test_same_solo_can_mask_a_different_batched_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = read_json(_REFERENCE)
    row = result["probes"][1]
    row["batch_sha256"] = row["solo_sha256"]
    row["changed_words"] = 0
    result["probes"].reverse()
    result["chip"] = "Apple M1 (Virtual)"
    result["macos_version"] = "15.8.3"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(result))
    main(["--compare", str(_REFERENCE), str(other)])
    lines = capsys.readouterr().out.splitlines()
    assert "Apple M2 Max" in lines[0] and "27.2.1" in lines[0]
    assert "Apple M1 (Virtual)" in lines[1] and "15.8.3" in lines[1]
    assert all(result["runtime"]["mlx_version"] in line for line in lines[:2])
    assert " ".join(lines[4].split()) == "dense.stock same same / changed / same 9 6"

    result["chip"] = "misleading\nA  extra label"
    other.write_text(json.dumps(result))
    with pytest.raises(SystemExit):
        main(["--compare", str(_REFERENCE), str(other)])
    assert "invalid chip" in capsys.readouterr().err
    result["chip"] = None

    for probe in result["probes"]:
        if probe["op"].startswith("paged_decode."):
            probe["input_sha256"] = "0" * 64
    other.write_text(json.dumps(result))
    with pytest.raises(SystemExit) as exc:
        main(["--compare", str(_REFERENCE), str(other)])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "input digests differ" in captured.err
    assert not captured.out


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("slot", 16, "slots"),
        ("shape", [32, 896, 1024], "geometry"),
        ("changed_words", 0, "count"),
        ("batch_sha256", "abc", "batch_sha256"),
        ("solo_sha256", "0" * 64, "solo reference"),
    ],
)
def test_inconsistent_comparisons_are_rejected(key: str, value: object, reason: str) -> None:
    data = read_json(_REFERENCE)
    data["probes"][0][key] = value
    with pytest.raises(ValueError, match=reason):
        probes(data)


def test_timings_require_a_live_capture(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--compare", str(_REFERENCE), str(_REFERENCE), "--timings"])
    assert exc.value.code == 2
    assert "--timings requires --out" in capsys.readouterr().err


def test_timings_report_median_of_pairs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Alternating calls take 1, 2, 2, 4 ms. The paired ratios are 2 and 0.5.
    ticks = iter((0, 1, 1, 3, 3, 5, 5, 9) * 2)
    timed = partial(measure_group, clock_ns=lambda: next(ticks) * 1_000_000)
    monkeypatch.setattr(chip_matrix, "measure_group", timed)
    monkeypatch.setattr(chip_matrix, "_PAIRS", 2)
    ops = ("dense.stock", "dense.split_k", "paged_decode.fixed", "paged_decode.canonical")
    calls: chip_matrix._Calls = {name: partial(str, name) for name in ops}
    seen: list[str] = []
    chip_matrix._print_timings(SimpleNamespace(eval=seen.extend, synchronize=lambda: None), calls)
    assert tuple(dict.fromkeys(seen)) == ops
    output = capsys.readouterr().out
    assert output.count("| 2.5000 | 2.0000 | 1.250\u00d7 |") == 2


@pytest.mark.metal
def test_capture_compares_the_same_probe_in_each_slot(tmp_path: Path) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    out = tmp_path / "chip.json"
    main(["--out", str(out)])
    recorded = out.read_bytes()
    main(["--out", str(out), "--timings"])
    assert out.read_bytes() == recorded
    capture = json.loads(recorded)
    assert capture["schema_version"] == 3
    reference = probes(read_json(_REFERENCE))
    for op, probe in probes(capture).items():
        baseline = "paged_decode.fixed" if op == "paged_decode.canonical" else op
        assert probe.inputs == reference[baseline].inputs
        if op not in ("dense.stock", "q4.stock"):
            assert probe.changed == (0, 0, 0)
