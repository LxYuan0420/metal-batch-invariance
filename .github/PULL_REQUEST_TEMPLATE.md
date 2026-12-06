## What

## Why

## How to test

```bash
uv run ruff check .
uv run ty check
uv run pytest
```

Metal changes also need:

```bash
uv run pytest -m metal
uv run mbi bench --quick --out results/ops.json
```
