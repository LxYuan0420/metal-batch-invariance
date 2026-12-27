"""The paged decode sweep must preserve each logical request across batch and layout."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from mbi.cli import main
from mbi.microbench import paged_decode
from mbi.microbench.paged_decode import DecodeDispatch, Geometry, make_inputs, measure_cells
from mbi.microbench.runtime import collect_runtime

_SMALL = Geometry(query_heads=2, kv_heads=1, head_dim=4)


def test_logical_kv_and_query_are_stable_across_layouts_and_batch_sizes() -> None:
    length = 33
    query, key, value, table = make_inputs(4, length, 16, _SMALL, 182)
    other_q, other_k, other_v, other_table = make_inputs(2, length, 32, _SMALL, 182)
    np.testing.assert_array_equal(query[:2], other_q)
    np.testing.assert_array_equal(np.sort(table.ravel()), np.arange(table.size))
    assert not np.array_equal(table.ravel(), np.arange(table.size))
    assert not np.array_equal(key[table[0]], key[table[1]])
    for left, right in ((key, other_k), (value, other_v)):
        for row in range(2):
            logical = left[table[row]].reshape(-1, 1, 4)[:length]
            other = right[other_table[row]].reshape(-1, 1, 4)[:length]
            np.testing.assert_array_equal(logical, other)


class LastRowDiffers:
    """Preserve each solo sign bit and flip only the last batched row's zero."""

    def prepare(
        self,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        tables: np.ndarray,
        sequence_length: int,
    ) -> Callable[[tuple[int, ...]], tuple[np.ndarray, DecodeDispatch]]:
        def run(rows: tuple[int, ...]) -> tuple[np.ndarray, DecodeDispatch]:
            out = query[list(rows)].copy()
            out[:, 0, 0] = 0.0
            if len(rows) > 1:
                out[-1, 0, 0] = -0.0
                return out, DecodeDispatch("per_token_ps0", 0, 1)
            return out, DecodeDispatch("per_token_ps512", 512, 2)

        return run


def test_compares_every_row_by_storage_bits_and_keeps_both_dispatches() -> None:
    cells = measure_cells(LastRowDiffers(), (1, 2, 4), (513,), (16, 32), _SMALL)
    assert [(c.block_size, c.batch_size, c.mismatching_rows) for c in cells] == [
        (16, 1, ()),
        (16, 2, (1,)),
        (16, 4, (3,)),
        (32, 1, ()),
        (32, 2, (1,)),
        (32, 4, (3,)),
    ]
    for cell in cells:
        assert cell.solo_dispatch == DecodeDispatch("per_token_ps512", 512, 2)
        assert cell.batched_dispatch.partitions == (1 if cell.batch_size > 1 else 2)


@pytest.mark.parametrize("failure", ["dtype", "shape", "non-finite", "solo dispatch"])
def test_invalid_outputs_cannot_be_reported_as_invariance(failure: str) -> None:
    class Invalid(LastRowDiffers):
        def prepare(
            self,
            query: np.ndarray,
            key: np.ndarray,
            value: np.ndarray,
            tables: np.ndarray,
            sequence_length: int,
        ) -> Callable[[tuple[int, ...]], tuple[np.ndarray, DecodeDispatch]]:
            decode = super().prepare(query, key, value, tables, sequence_length)

            def run(rows: tuple[int, ...]) -> tuple[np.ndarray, DecodeDispatch]:
                output, route = decode(rows)
                if failure == "dtype":
                    output = output.astype(np.float32)
                elif failure == "shape":
                    output = output[:0]
                elif failure == "non-finite":
                    output[0, 0, 0] = np.inf
                elif rows == (1,):
                    route = DecodeDispatch("per_token_ps0", 0, 1)
                return output, route

            return run

    with pytest.raises(RuntimeError, match=r"non-finite|expected fp16|solo dispatch"):
        measure_cells(Invalid(), (1, 2), (17,), (16,), _SMALL)


@pytest.mark.parametrize("extra", [("--m-range", "1:2"), ("--repeats", "2")])
def test_paged_cli_rejects_unrelated_axes_before_loading_engine(
    extra: tuple[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "paged.json"
    assert main(["bench", "--op", "paged_decode", *extra, "--out", str(target)]) == 2
    assert extra[0] in capsys.readouterr().err
    assert not target.exists()


def test_paged_cli_requires_distinct_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "paged.json"
    target.write_text("original")
    target.with_suffix(".png").symlink_to(target)
    assert main(["bench", "--op", "paged_decode", "--out", str(target)]) == 2
    assert "distinct" in capsys.readouterr().err
    assert target.read_text() == "original"


def test_paged_cli_writes_same_measurement_to_json_and_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells = measure_cells(LastRowDiffers(), (1, 2), (513,), (16,), _SMALL)
    study = paged_decode.PagedDecodeStudy(
        runtime=collect_runtime({}),
        plugin_version="fixture",
        plugin_binary_sha256="a" * 64,
        detected_gpu_cores=0,
        min_decode_grid=32,
        numpy_version=np.__version__,
        geometry=_SMALL,
        dtype="float16",
        seed=182,
        cells=cells,
    )
    monkeypatch.setattr(paged_decode, "measure", lambda *, quick: study)
    path = tmp_path / "new" / "paged.json"
    assert main(["bench", "--quick", "--op", "paged_decode", "--out", str(path)]) == 0
    payload = json.loads(path.read_text())
    assert payload["op"] == "paged_decode" and payload["geometry"]["head_dim"] == 4
    assert payload["cells"][1]["mismatching_rows"] == [1]
    assert payload["cells"][1]["batched_dispatch"]["partitions"] == 1
    assert payload["cells"][1]["solo_dispatch"]["partitions"] == 2
    assert path.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
