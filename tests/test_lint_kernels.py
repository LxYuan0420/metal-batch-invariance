"""Check physical source locations and exemptions in standalone and embedded Metal."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.lint_kernels import lint_kernels


def _locations(directory: Path) -> list[str]:
    locations = []
    for diagnostic in lint_kernels(directory):
        location, _, message = diagnostic.partition(": ")
        assert message.strip(), diagnostic
        locations.append(location)
    return sorted(locations)


@pytest.mark.parametrize(
    "bound", ["M", "batch_size", "threads_per_grid.y", "threadgroups_per_grid.x", "lhs_shape[0]"]
)
def test_loop_bounds_and_transitive_aliases(tmp_path: Path, bound: str) -> None:
    kernels = tmp_path / "ops"
    kernels.mkdir()
    (kernels / "sum.metal").write_text(
        f"for (uint i = 0; i < {bound}; ++i) sum += x[i];\n"
        f"const uint height = {bound};\n"
        "uint stop = (height + 1) / 2;\n"
        "while (stop > 0) sum += x[--stop];\n"
    )
    assert _locations(tmp_path) == ["ops/sum.metal:1", "ops/sum.metal:4"]


def test_embedded_source_and_header_use_python_line_numbers_without_import(tmp_path: Path) -> None:
    (tmp_path / "wrapped.py").write_text(
        'raise AssertionError("must not execute this module")\n'
        'UNUSED = "while (M) {}"\n'
        'SOURCE = r"""\n'
        "const uint height = weights_shape[0];\n"
        "if (K == 0) { return; }\n"
        "for (uint k = 0; k < height; ++k) sum += w[k];\n"
        '"""\n'
        "mx.fast.metal_kernel(\n"
        "    source=SOURCE,\n"
        '    header="""inline void accumulate(device atomic_uint* out) {\n'
        "        atomic_fetch_add_explicit(out, 1u, memory_order_relaxed);\n"
        '    }""",\n'
        ")\n"
    )
    assert _locations(tmp_path) == ["wrapped.py:11", "wrapped.py:6"]


def test_command_rejects_grid_argument_and_accepts_fixed_width(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = shutil.copy(
        Path(__file__).resolve().parents[1] / "scripts" / "lint_kernels.py", scripts
    )
    kernels = tmp_path / "mbi" / "kernels"
    kernels.mkdir(parents=True)
    source = kernels / "reduce.metal"
    code = (
        "kernel void reduce(uint3 grid [[threads_per_grid]]) {\n"
        "    for (uint k = 0;\n"
        "         k < min(uint(K), grid.y); ++k) sum += x[k];\n"
        "}\n"
    )
    source.write_text(code)
    command = [sys.executable, script]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stderr.startswith("reduce.metal:2: ")
    source.write_text(code.replace("grid.y", "BLOCK"))
    subprocess.run(command, check=True)


def test_position_indexing_comments_and_line_scoped_exemptions(tmp_path: Path) -> None:
    (tmp_path / "reduce.metal").write_text(
        "/* while (batch_size) {\n"
        "    atomic_fetch_add_explicit(out, 1u, memory_order_relaxed); } */\n"
        "const uint row = thread_position_in_grid.y; // while (M) {}\n"
        "for (uint k = 0; k < x_shape[1]; ++k) sum += x[row * K + k];\n"
        "for (uint i = 0; i < M; ++i) y[i] = 0; // mbi-lint: allow independent stores\n"
        "// mbi-lint: allow this comment cannot exempt the next line\n"
        "while (remaining < M) ++remaining;\n"
        "atomic_fetch_add_explicit(out, 1u, memory_order_relaxed); // mbi-lint: allow  \n"
    )
    assert _locations(tmp_path) == ["reduce.metal:7", "reduce.metal:8"]


def test_grid_aliases_follow_declarations_and_stop_at_kernel_boundaries(tmp_path: Path) -> None:
    (tmp_path / "scope.metal").write_text(
        "kernel void first(uint3 shape [[threads_per_grid]]) {\n"
        "    uint start = 0, height = min(uint(K), shape.y);\n"
        "    for (uint i = start; i < height; ++i) sum += x[i];\n"
        "    uint stop = 0; stop += batch_size;\n"
        "    while (stop > 0) sum += x[--stop];\n"
        "    for (uint stop = 0; stop < K; ++stop) sum += x[stop];\n"
        "}\n"
        "kernel void second(uint shape, uint height) {\n"
        "    for (uint k = 0; k < min(shape, height); ++k) sum += x[k];\n"
        "}\n"
    )
    assert _locations(tmp_path) == ["scope.metal:3", "scope.metal:5"]


def test_conditional_overwrite_and_loop_shadow_preserve_outer_alias(tmp_path: Path) -> None:
    (tmp_path / "scope.metal").write_text(
        "uint count = threadgroups_per_grid.y;\n"
        "if (flag) count = 4;\n"
        "for (uint i = 0; i < count; ++i) sum += x[i];\n"
        "for (uint count = 0, end = count + K; count < end; ++count) sum += x[count];\n"
        "while (count > 0) sum += x[--count];\n"
    )
    assert _locations(tmp_path) == ["scope.metal:3", "scope.metal:5"]


def test_loop_initializers_read_aliases_before_later_shadowing(tmp_path: Path) -> None:
    (tmp_path / "init.metal").write_text(
        "uint end = batch_size;\n"
        "for (uint i = min(end, K), end = K; i < end; ++i) sum += x[i];\n"
        "for (uint i = K; i > 0; i -= end) sum += x[i];\n"
    )
    assert _locations(tmp_path) == ["init.metal:2", "init.metal:3"]


def test_annotated_constants_and_dynamic_sources(tmp_path: Path) -> None:
    (tmp_path / "op.py").write_text(
        'GOOD: str = "for (uint k = 0; k < K; ++k) sum += x[k];"\n'
        'metal_kernel("op", [], [], GOOD)\n'
        "metal_kernel(*args)\n"
        "metal_kernel(**kwargs)\n"
        "metal_kernel(source=render())\n"
    )
    assert _locations(tmp_path) == ["op.py:3", "op.py:4", "op.py:5"]
