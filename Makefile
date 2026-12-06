.PHONY: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run ty check

test:
	uv run pytest --cov --cov-report=term-missing

test-metal:
	uv run pytest -m metal -q
	uv run mbi bench --quick --out results/ci-bench.json
