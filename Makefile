.PHONY: lint test test-metal check-docs reproduce check-results

lint:
	uv run python scripts/lint_kernels.py
	uv run ruff check .
	uv run ruff format --check .
	uv run ty check

reproduce check-results:
	uv run --frozen python -m scripts.reproduce $(if $(filter check-results,$@),--check)

test:
	uv run pytest --cov --cov-report=term-missing

test-metal:
	uv run pytest -m metal -q
	uv run mbi bench --quick --out results/ci-bench.json

check-docs:
	git ls-files -z -- ':!uv.lock' | xargs -0 uv run --locked codespell --check-hidden --
	uv run --locked mkdocs build --strict
