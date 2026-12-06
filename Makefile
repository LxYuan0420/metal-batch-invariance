.PHONY: lint test test-metal

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run ty check

test:
	uv run pytest -m "not metal" --cov --cov-report=term-missing

test-metal:
	uv run pytest -m metal
