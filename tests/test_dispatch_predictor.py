"""Check source-predicted dense matmul families independently of the GPU."""

from dataclasses import replace

import pytest
from mbi.microbench.dense_dispatch import predict_path
from mbi.microbench.runtime import MlxRuntime

_STUDY = MlxRuntime(
    "0.32.4", "36969c094354086e15d2a327a9c50feb20b9cf11", "release_tag", "applegpu_g14s", None
)
_LOCKED = replace(
    _STUDY, mlx_version="0.32.5", source_sha="cfc675e9e59cb6ee29a647cf8fe87ef844eff879"
)


@pytest.mark.parametrize("runtime", [_STUDY, _LOCKED])
@pytest.mark.parametrize(
    ("m", "n", "k", "expected"),
    [
        (1, 1, 256, "dot"),
        (1, 256, 256, "gemv"),
        (4, 1, 256, "gemv"),
        (4, 64, 127, "gemm"),
        (4, 64, 128, "split_k"),
        (4, 256, 255, "gemm"),
        (4, 256, 256, "split_k"),
        (512, 32, 256, "gemm"),
        (64, 8192, 8192, "split_k"),
        (65, 8192, 8192, "gemm"),
    ],
)
def test_m2_max(runtime: MlxRuntime, m: int, n: int, k: int, expected: str) -> None:
    assert predict_path(m, n, k, runtime=runtime, dtype="float16") == expected


@pytest.mark.parametrize(
    ("architecture", "m", "n", "k", "dtype", "expected"),
    [
        ("applegpu_g14g", 64, 8192, 8192, "float32", "gemm"),
        ("applegpu_g14d", 64, 8192, 8192, "float32", "split_k"),
        ("applegpu_g15g", 1, 256, 256, "float16", "gemv"),
        ("applegpu_g15g", 2, 256, 256, "float16", "gemv_wide"),
        ("applegpu_g16s", 15, 512, 256, "bfloat16", "gemv_wide"),
        ("applegpu_g16s", 16, 512, 256, "bfloat16", "gemm"),
        ("applegpu_g16s", 2, 256, 258, "bfloat16", "split_k"),
        ("applegpu_g16s", 2, 256, 256, "float32", "split_k"),
        ("applegpu_g17g", 2, 256, 256, "float16", "gemv_wide"),
        ("applegpu_g17g", 16, 256, 256, "float16", "unknown"),
        ("applegpu_g17p", 16, 256, 256, "float16", "split_k"),
        ("applegpu_g18p", 16, 256, 256, "float16", "unknown"),
    ],
)
def test_architecture_and_dtype(
    architecture: str, m: int, n: int, k: int, dtype: str, expected: str
) -> None:
    runtime = replace(_LOCKED, architecture=architecture)
    assert predict_path(m, n, k, runtime=runtime, dtype=dtype) == expected


@pytest.mark.parametrize(
    "runtime",
    [
        replace(_LOCKED, architecture=None),
        replace(_LOCKED, architecture="Apple M2 Max"),
        replace(_LOCKED, source_sha="f" * 40, source_kind="build_commit"),
        replace(_LOCKED, source_kind="unknown"),
    ],
)
def test_unverified_runtime(runtime: MlxRuntime) -> None:
    assert predict_path(1, 128, 128, runtime=runtime, dtype="float32") == "unknown"


@pytest.mark.parametrize(("m", "n", "k", "dtype"), [(0, 64, 64, "float16"), (1, 1, 1, "int32")])
def test_outside_study_domain(m: int, n: int, k: int, dtype: str) -> None:
    assert predict_path(m, n, k, runtime=_LOCKED, dtype=dtype) == "unknown"
