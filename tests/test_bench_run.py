import pytest
from mbi.metal_probe import metal_status
from mbi.microbench.run import run_bench


def test_bench_refuses_to_invent_numbers_without_mlx() -> None:
    with pytest.raises(RuntimeError, match="Apple Silicon"):
        run_bench(quick=True)
    with pytest.raises(ValueError):
        run_bench(quick=True, repeats=0)


@pytest.mark.metal
def test_quick_bench_compares_each_shape_to_batch_one() -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    rows = run_bench(quick=True, repeats=1)
    assert rows
    assert {row.op for row in rows} == {"quantized_matmul", "dense_matmul", "paged_decode"}
    assert all(row.repeats == 1 for row in rows)
    assert all(isinstance(row.bitwise_equal, bool) for row in rows)
