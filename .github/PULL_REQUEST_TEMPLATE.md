This PR is:

- To <!-- describe the first outcome -->
- To <!-- describe the second outcome -->

Closes #<!-- issue number -->

## Acceptance criteria

- [ ] <!-- Copy the issue criteria and check the ones verified. -->

## How to test

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest --cov
```

For Metal changes, include the chip and test results.

```bash
uv run pytest -m metal
uv run mbi bench --quick --out results/ops.json
```
