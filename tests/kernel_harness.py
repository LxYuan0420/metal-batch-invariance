"""Shared kernel checks.

Row invariance requires identical output dtype, shape and bytes. Only the separate
numerical oracle check accepts tolerances. A Metal adapter must materialize the full
output before returning it; expose bf16 as a uint16 view for the bitwise check.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any

import numpy as np
import pytest
from hypothesis import strategies as st
from mbi.batch import slots_for
from mbi.microbench.mlx_eval import output_bits
from mbi.spec_inputs import KernelShape, probe_batch


class RowBitsMismatch(AssertionError):
    """A probe's bytes changed while its output shape and dtype stayed the same."""


def assert_projection_rows(mx: Any, inputs: Any, width: int, project: Callable[[Any], Any]) -> None:
    """Move rows across tiles and compare each output word with its own singleton."""

    def words(x: Any) -> np.ndarray:
        result = project(x)
        assert result.dtype == x.dtype and result.shape == (x.shape[0], width)
        return np.asarray(output_bits(mx, result))

    rows = inputs.shape[0]
    solo = np.concatenate([words(inputs[i : i + 1]) for i in range(rows)])
    for m in range(1, rows + 1):
        order = (np.arange(m, dtype=np.int32) + m) % rows
        np.testing.assert_array_equal(words(inputs[mx.array(order)]), solo[order], err_msg=f"M={m}")


def _output(op: Callable[[np.ndarray], np.ndarray], batch: np.ndarray) -> np.ndarray:
    output = op(batch)
    if output.shape[:1] != (len(batch),) or output.size == 0:
        raise AssertionError(f"expected {len(batch)} nonempty output rows, got {output.shape}")
    if output.dtype.kind not in "biufc":
        raise AssertionError(f"expected numeric output or raw integer words, got {output.dtype}")
    return output


def assert_row_invariant(
    op: Callable[[np.ndarray], np.ndarray],
    make_inputs: Callable[[int], np.ndarray],
    batch_sizes: Sequence[int],
    slots: str = "0,mid,last",
    *,
    probe_rows: Sequence[int] = (0,),
) -> None:
    """Compare each probe alone with the same input at each physical batch slot.

    make_inputs(size) constructs a single pool of exactly size rows. op owns its
    fixed weights and returns all output rows. For operators with several batched
    operands, the pool can hold row IDs that select all operands together.
    Each probe must differ from its fillers, which retain their original order.
    A mismatch identifies the logical probe and physical slot.
    """
    if not batch_sizes or min(batch_sizes) < 1 or max(batch_sizes) < 2:
        raise ValueError("batch_sizes must be positive and include a batch larger than one")
    size = max(batch_sizes)
    if not probe_rows or min(probe_rows) < 0 or max(probe_rows) >= size:
        raise ValueError(f"probe_rows must select at least one row from the pool of {size}")
    placements = [(m, slots_for(slots, m)) for m in batch_sizes if m > 1]
    pool = make_inputs(size)
    if pool.shape[:1] != (size,) or pool.size == 0:
        raise ValueError(f"expected an input pool of {size} nonempty rows, got {pool.shape}")

    for probe in probe_rows:
        probe_bytes = pool[probe].tobytes()
        if any(pool[index].tobytes() == probe_bytes for index in range(size) if index != probe):
            raise ValueError(f"probe {probe} must differ from every filler row")
        solo = _output(op, pool[[probe]])
        expected = solo.tobytes()
        for m, positions in placements:
            for slot in positions:
                indices = probe_batch(probe, m, slot)
                result = _output(op, pool[indices])[slot : slot + 1]
                context = f"probe={probe}, M={m}, slot={slot}"
                if result.shape != solo.shape or result.dtype != solo.dtype:
                    raise AssertionError(
                        f"{context}: expected {solo.shape} {solo.dtype}, "
                        f"got {result.shape} {result.dtype}"
                    )
                actual = result.tobytes()
                if expected != actual:
                    offset = next(
                        i for i, (a, b) in enumerate(zip(expected, actual, strict=True)) if a != b
                    )
                    raise RowBitsMismatch(
                        f"{context}: byte {offset} differs "
                        f"(expected {expected[offset]:#04x}, got {actual[offset]:#04x})"
                    )


def paged_decode_oracle(
    query: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    blocks: np.ndarray,
    length: int,
    scale: float,
) -> np.ndarray:
    """Gather live tokens for one request and compute full-context attention in float64."""
    heads = query.shape[0]
    kv_heads = keys.shape[2]
    grouped = np.arange(heads) // (heads // kv_heads)
    pages, offsets = np.divmod(np.arange(length), keys.shape[1])
    k = keys[blocks[pages], offsets].astype(np.float64)
    v = values[blocks[pages], offsets].astype(np.float64)
    logits = np.einsum("hd,lhd->hl", query.astype(np.float64), k[:, grouped]) * scale
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return np.einsum("hl,lhd->hd", probabilities, v[:, grouped])


def assert_close_to_oracle(
    actual: np.ndarray, expected: np.ndarray, *, rtol: float, atol: float
) -> None:
    """Compare numerical output to a separately computed float64 oracle.

    The caller supplies both tolerances for its operation, dtype and input range.
    Each finite error must be at most atol + rtol * abs(expected). Infinities
    must have matching positions and signs. NaNs fail the numerical check.
    """
    if actual.dtype.kind != "f":
        raise ValueError("numerical output must have a floating dtype")
    if expected.size == 0:
        raise ValueError("oracle must be nonempty")
    if expected.dtype != np.float64:
        raise ValueError("oracle must have dtype float64")
    if actual.shape != expected.shape:
        raise AssertionError(f"oracle shape {expected.shape} differs from output {actual.shape}")
    if not (isfinite(rtol) and isfinite(atol)) or min(rtol, atol) < 0:
        raise ValueError("oracle tolerances must be finite and nonnegative")
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False)


def stock_must_fail(*, reason: str) -> pytest.MarkDecorator:
    """Require a measured stock shape to diverge; backend and contract errors fail normally."""
    return pytest.mark.xfail(strict=True, raises=RowBitsMismatch, reason=reason)


@st.composite
def aligned_shapes(draw: st.DrawFn) -> KernelShape:
    """Generate small multirow projections with whole affine groups and 8-wide output blocks."""
    group_size = draw(st.sampled_from((32, 64, 128)))
    groups = draw(st.integers(1, 2))
    output_blocks = draw(st.integers(1, 4))
    return KernelShape.aligned(
        rows=draw(st.integers(2, 8)),
        group_size=group_size,
        groups=groups,
        output_blocks=output_blocks,
    )
