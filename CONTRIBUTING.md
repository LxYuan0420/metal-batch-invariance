# Contributing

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

Install the git hooks if you want them locally:

```bash
uv run pre-commit install
```

## Tests

GPU tests use `pytest.mark.metal`. A local run skips them when Metal is unavailable. Set `MBI_REQUIRE_METAL=1` to make a missing device fail the run.

The default branch requires the GitHub Actions checks `ubuntu` and `macos-metal`. The CPU jobs on Ubuntu and macOS run lint, type checks, and the test suite without Metal extras. The `macos-metal` job installs the Metal extras on a macOS 15 ARM runner, requires a working GPU, runs the marked tests, and executes the quick benchmark. Each successful GPU job uploads `metal-results` with the JUnit XML and benchmark JSON. The job summary counts bitwise-equal shapes for each operator. Use physical hardware for performance measurements.

Do not weaken a bitwise check to a tolerance to make a kernel pass. A batch-invariant kernel matches batch size 1 in the float bits. Tolerances belong to comparisons against a different algorithm (for example the NumPy reference in float64 versus the Metal kernel in float32).

## Commits

Conventional, concise subjects: `feat(harness): add batch sweep runner`.

The harness, the kernels, and the reports are the product. Keep a change reviewable: one concern per branch.

## What runs where

| Path | Ubuntu CI | macOS CI | A laptop that is not a Mac |
| --- | --- | --- | --- |
| Prompt checksums, metrics, reports, fake backend, bisect scaffolding | yes | yes | yes |
| MLX kernels, op bench, mlx-lm layer hook against a real model | no | kernels and bench | no |
| `vllm.LLM.generate` through vllm-metal | no | no | no |

The vLLM engine path is written against the current `LLM` and `SamplingParams` APIs and is not executed in CI. Treat a failure there as untested until it has been run on a Mac with vllm-metal installed.

## Results

Generated JSON, Markdown, and plots go under `runs/` or `results/` and are gitignored. `results/README.md` is the template for numbers collected on a machine. Commit a result only when it is a small, reviewed fixture.
