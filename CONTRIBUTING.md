# Contributing

For issue selection, commit identity and the PR checklist, see the
[contributor workflow](docs/AGENTS.md). The [architecture overview](docs/architecture.md) maps measurement, storage, reports and kernel integration to their modules.

## Setup

Python 3.11 or newer.

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

Metal kernels and the mlx-lm backend need macOS on Apple Silicon:

```bash
uv sync --group dev --extra metal
uv run pytest -m metal
uv run mbi bench --quick --out results/ops.json
```

`make lint`, `make test`, and `make test-metal` wrap the same commands.

Run `python3 scripts/lint_kernels.py` to check Metal loops without installing
MLX. The check reads `.metal`, `.h` and `.hpp` files under `mbi/kernels` and
literal MLX kernel sources and headers in Python. Use an inline string or
a module constant so the check can read it without importing the wrapper.

The check flags row counts, grid dimensions and simple aliases in `for` and
`while` headers. A later assignment can be conditional, so the check keeps
possible aliases until the function ends. It also flags atomic updates. To allow
a safe use, put `// mbi-lint: allow independent stores` on the flagged line
and replace the reason with the actual justification. This is a source
check. It cannot trace arbitrary function calls or prove bitwise equality.
Keep the single-row comparisons in the kernel tests.

Install the git hooks if you want them locally:

```bash
uv run pre-commit install
```

## Tests

Run `uv run pytest -m hypothesis` for the CPU property suite. The default
`mbi-ci` profile uses reproducible examples. The nightly Ubuntu job uses
`mbi-nightly`, which draws up to 500 examples per property. To reproduce that
run locally, use `uv run pytest -m hypothesis --hypothesis-profile=mbi-nightly`.

The default and nightly property suites check that the kernel harness detects two deliberately
batch-dependent dense reductions. One reverses K, the other adds two partial
sums. Each must change the stored bits of a probe row on an input where the
original reference passes. Run these checks alone with the following command.

```bash
uv run pytest -v tests/test_locked_matmul_reference.py -k batch_dependent_reduction_order
```

GPU tests use `pytest.mark.metal`. A local run skips them when Metal is unavailable. Set `MBI_REQUIRE_METAL=1` to make a missing device fail the run.

The default branch requires the GitHub Actions checks `ubuntu` and `macos-metal`. The CPU jobs on Ubuntu and macOS run lint, type checks, and the test suite without Metal extras. The `macos-metal` job installs the Metal extras on a macOS 15 ARM runner, requires a working GPU, runs the marked tests, and executes the quick benchmark. Each successful GPU job uploads `metal-results` with the JUnit XML and benchmark JSON. The job summary counts bitwise-equal shapes for each operator. Use physical hardware for performance measurements.

Do not weaken a bitwise check to a tolerance to make a kernel pass. A batch-invariant kernel matches batch size 1 in the float bits. Tolerances belong to comparisons against a different algorithm (for example the NumPy reference in float64 versus the Metal kernel in float32).

Kernel tests share [the row-invariance harness](tests/kernel_harness.py).
Give it a fixed input pool and an operator that returns the whole materialized
output. Each probe must differ from every filler so that moving it between slots
changes the batch. Fillers may repeat.
Use an independent float64 oracle to check numerical correctness, with a
tolerance justified for the tested dtype and input range. A strict
`stock_must_fail` test records a known stock bit mismatch on Metal. If the
stock path starts matching, recheck the fixture and the measured dispatch.

## Commits

Conventional, concise subjects: `feat(harness): add batch sweep runner`.

The harness, the kernels, and the reports are the product. Keep a change reviewable: one concern per branch.

## What runs where

| Path | Ubuntu CI | macOS CI | A laptop that is not a Mac |
| --- | --- | --- | --- |
| Prompt checksums, metrics, reports, fake backend, bisect scaffolding | yes | yes | yes |
| Shared generation contract (`tests/test_backend_contract.py`) | fake | fake and mlx-lm | fake |
| MLX kernels, op bench, mlx-lm layer hook against a real model | no | kernels and bench | no |
| `vllm.LLM.generate` through vllm-metal | no | no | no |

On an Apple Silicon Mac with vllm-metal installed, run `python -m pytest tests/test_backend_contract.py -v -rs` in that engine's environment. The suite creates a tiny local checkpoint, so the two real backends can load the same weights without downloading a model. Each missing optional backend is reported as a skip.

## Repository checks

Run `uv lock --check` and `make check-docs` alongside the normal CPU checks.
The docs check spell-checks tracked files and builds every documentation page
with warnings treated as errors. The generated site is in `.cache/doc-site/`.

The **Dependency status** workflow reports available Python and GitHub Actions
versions monthly and on demand. Review its job summary before preparing a
dependency update. The workflow has read-only access. The maintainer owns
the branch, dependency changes and PR for each update.

## Results

Generated JSON, Markdown, and plots go under `runs/` or `results/` and are gitignored. `results/README.md` is the template for numbers collected on a machine. Commit a result only when it is a small, reviewed fixture.

## Community

The [maintainers](.github/MAINTAINERS.md) review changes under the
[project governance policy](.github/GOVERNANCE.md). See the
[code of conduct](.github/CODE_OF_CONDUCT.md) for community standards
and private reporting.
