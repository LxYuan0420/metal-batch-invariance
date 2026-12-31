"""Check the rank order, precision and single-writer contract of the all-sum study."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from mbi.cli import main
from mbi.metal_probe import metal_status
from mbi.microbench import collectives


@pytest.mark.parametrize("error", [0.0, 1.0, float("nan")])
def test_rank_agreement_before_reporting(error: float) -> None:
    """Exchange real NumPy partials. A mismatch on one rank must fail both ranks."""
    barrier = Barrier(2, timeout=10)
    buffers = [np.empty(0), np.empty(0)]

    def exchange(x: np.ndarray, group: Any) -> list[np.ndarray]:
        buffers[group.rank()] = x
        barrier.wait()
        snapshot = buffers.copy()
        barrier.wait()
        return snapshot

    def gather(x: np.ndarray, *, group: Any) -> np.ndarray:
        received = np.concatenate(exchange(x, group))
        if group.rank() == 1:
            received[0, 0] += error
        return received

    def add(x: np.ndarray, *, group: Any) -> np.ndarray:
        return np.add(*exchange(x, group))

    mx = SimpleNamespace(
        distributed=SimpleNamespace(all_gather=gather, all_sum=add),
        array=np.array,
        int32=np.int32,
        eval=lambda _: None,
        synchronize=lambda: None,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(
                collectives.run_rank, mx, SimpleNamespace(size=lambda: 2, rank=lambda i=i: i), 2
            )
            for i in range(2)
        ]
        for job in jobs:
            if error:
                with pytest.raises(RuntimeError, match="on 1 rank"):
                    job.result()
            else:
                for case in job.result():
                    assert not any(case["fixed"].values())
                    assert case["fixed"] == case["native"]


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_rank_pairs_match_the_same_four_leaves(dtype: str) -> None:
    for size in (1, 2, 4):
        ranks = [collectives.inputs(i, size, dtype) for i in range(size)]
        partials = np.stack([local for local, _ in ranks])
        reference = ranks[0][1]
        assert collectives.pairwise(partials).tobytes() == reference.tobytes()
    with pytest.raises(ValueError, match="four"):
        collectives.pairwise(partials[:3])


def test_comparison_counts_signed_zero_and_rejects_bad_results() -> None:
    values = np.zeros((5, 4), dtype=np.float32)
    reference = values.copy()
    reference[2, 0] = -0.0

    solo = {2: values[2:3]}
    result = collectives.compare(reference, solo, reference)
    assert result == {"changed_vs_solo": 1, "changed_vs_four_shards": 0}
    with pytest.raises(ValueError, match="precision"):
        collectives.compare(reference, solo, reference.astype(np.float16))
    reference[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        collectives.compare(reference, solo, reference)


@pytest.mark.parametrize(("size", "rank"), [(1, 0), (2, 1), (3, 0), (4, 0)])
def test_ring_validates_launched_membership(
    monkeypatch: pytest.MonkeyPatch, size: int, rank: int
) -> None:
    monkeypatch.setenv("MLX_RANK", str(rank))

    def init(*, strict: bool, backend: str) -> SimpleNamespace:
        assert strict and backend == "ring"
        return SimpleNamespace(size=lambda: size, rank=lambda: 0)

    mx = SimpleNamespace(distributed=SimpleNamespace(init=init))
    if size in (1, 2):
        with pytest.raises(RuntimeError, match="membership"):
            collectives.ring(mx)
    elif size == 3:
        with pytest.raises(ValueError, match="ranks"):
            collectives.ring(mx)
    else:
        assert collectives.ring(mx).size() == 4


def test_only_leader_publishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ring.json"
    args = ["bench", "--op", "all_sum", "--out", str(path)]
    assert main([*args, "--repeats", "0"]) == 2
    assert main([*args[:-1], "wrong.csv"]) == 2
    monkeypatch.setattr(collectives, "metal_status", lambda: (False, "offline"))
    assert main(args) == 1
    monkeypatch.setattr(collectives, "measure", lambda *, repeats: None)
    assert main(args) == 0 and not path.exists()
    monkeypatch.setattr(collectives, "measure", lambda *, repeats: {"world_size": 2, "n": repeats})
    assert main([*args, "--repeats", "4"]) == 0
    assert json.loads(path.read_text()) == {"world_size": 2, "n": 4}


@pytest.mark.metal
def test_single_rank_control() -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    result = collectives.measure(repeats=2)
    assert result is not None and result["world_size"] == 1
    assert [case["dtype"] for case in result["cases"]] == ["float16", "float32"]
    for case in result["cases"]:
        assert (
            case["fixed"] == case["native"] == {"changed_vs_solo": 0, "changed_vs_four_shards": 0}
        )
        assert len(case["native_ms"]) == len(case["fixed_ms"]) == 2
