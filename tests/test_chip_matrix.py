"""Check logical-word encoding and the cross-chip measurement artifact."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from examples.chip_matrix import _digest, main, probes
from mbi.metal_probe import metal_status
from scripts.result_sources import ROOT, read_json

_REFERENCE = ROOT / "results/chip-matrix/m2-max.json"


def test_digest_preserves_signed_zero_and_logical_word_order() -> None:
    row = np.array([-0.0, 7.0, 1.0], dtype=">f2")[::2]
    table = np.array([1], dtype=">i4")
    expected = bytes.fromhex("0080 003c 01000000")
    assert _digest(row, table) == hashlib.sha256(expected).hexdigest()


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
    assert "0.32.5" in lines[0] and "0.32.5" in lines[1]
    assert " ".join(lines[4].split()) == "dense.stock same same / changed / same 9 6"

    result["chip"] = "misleading\nA  extra label"
    other.write_text(json.dumps(result))
    with pytest.raises(SystemExit):
        main(["--compare", str(_REFERENCE), str(other)])
    assert "invalid chip" in capsys.readouterr().err
    result["chip"] = None

    for probe in result["probes"]:
        if probe["op"] == "paged_decode.fixed":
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


@pytest.mark.metal
def test_capture_compares_the_same_probe_in_each_slot(tmp_path: Path) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    out = tmp_path / "chip.json"
    main(["--out", str(out)])
    capture = json.loads(out.read_bytes())
    reference = probes(read_json(_REFERENCE))
    for op, probe in probes(capture).items():
        assert probe.inputs == reference[op].inputs
        if op != "dense.stock":
            assert probe.changed == (0, 0, 0)
