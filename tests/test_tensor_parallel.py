"""Check rounding boundaries and the local launcher contract."""

import subprocess
import sys
from importlib import import_module

import numpy as np
import pytest
from examples.tensor_parallel import project_rows
from examples.verify_tensor_parallel import check, run
from mbi.metal_probe import metal_status
from mbi.microbench.collectives import pairwise


def test_each_rank_must_exit_cleanly_and_match_the_one_rank_control() -> None:
    digest = "a" * 64
    reference = check(f"Qwen2 logits 1 0 {digest}", 1, None)
    first = f"Qwen2 logits 2 0 {digest}\nNode with rank 0 completed\n"
    second = f"Qwen2 logits 2 1 {digest}\n"
    done = "Node with rank 1 completed\n"
    assert check(second + done + first, 2, reference) == digest
    with pytest.raises(RuntimeError, match="clean worker exit"):
        check(first + second + "Node with rank 1 exited with code 7", 2, reference)
    for invalid in ("", second * 2, second.replace("2 1", "4 1"), second.replace("2 1", "2 0")):
        with pytest.raises(RuntimeError, match="unexpected set"):
            check(first + invalid + done, 2, reference)
    with pytest.raises(RuntimeError, match="disagree"):
        check(first + second + done, 2, "b" * 64)


def test_launcher_failure_and_timeout() -> None:
    with pytest.raises(RuntimeError, match="code 7"):
        run([sys.executable, "-c", "raise SystemExit(7)"])
    with pytest.raises(subprocess.TimeoutExpired):
        run([sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.1)


@pytest.mark.metal
def test_projection_rounds_at_the_same_four_boundaries() -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = import_module("mlx.core")
    # In FP16, 2048 + 1 rounds to 2048 but -2048 + 1 is exact.
    values = np.zeros((1, 256), dtype=np.float16)
    values[0, ::64] = [2048, 1, -2048, 1]
    x, w = mx.array(values), mx.ones((1, 256), dtype=mx.float16)
    assert project_rows(mx, x, w, 1).item() == 2
    for size in (1, 2, 4):
        shards = zip(mx.split(x, size, axis=1), mx.split(w, size, axis=1), strict=True)
        partials = [project_rows(mx, a, b, 4 // size) for a, b in shards]
        assert pairwise(mx.stack(partials)).item() == 1
