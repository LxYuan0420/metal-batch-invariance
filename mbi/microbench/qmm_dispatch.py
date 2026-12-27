"""Source-backed threshold for stock transposed, shared-weight QMM on Metal."""

from mbi.microbench.runtime import MlxRuntime as QmmRuntime
from mbi.microbench.runtime import collect_runtime

__all__ = ["QmmRuntime", "collect_runtime", "vector_limit"]

# The two upper bounds partition both the input and output feature dimensions.
_SMALL = 2048
_MEDIUM = 4096


def vector_limit(runtime: QmmRuntime, k: int, n: int) -> int | None:
    """Return the pinned get_qmv_batch_limit(K, N) for transposed, shared weights.

    The generic matrix branch tests M >= limit. MLX 0.32.5 tries specialized
    QMV MMA and NAX split-K paths before this test.
    """
    architecture = runtime.pinned_architecture()
    if architecture is None or min(k, n) < 1:
        return None
    generation, suffix = architecture
    # Triples follow get_qmv_batch_limit, in increasing order of feature dimensions.
    if suffix == "d":
        limits = (32, 18, 12)
    elif generation >= 17:
        limits = (33, 25, 13)
    elif generation >= 15:
        limits = (13, 15, 13)
    elif generation >= 13:
        limits = (14, 10, 7 if generation == 13 and suffix == "s" else 6)
    else:
        limits = (18, 12, 10)
    dimension = max(k, n)
    if dimension <= _SMALL:
        return limits[0]
    if dimension <= _MEDIUM:
        return limits[1]
    return limits[2]
