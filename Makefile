.PHONY: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run ty check

test:
	uv run pytest --cov --cov-report=term-missing
