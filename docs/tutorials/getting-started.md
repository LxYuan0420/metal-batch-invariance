---
quadrant: tutorial
---

# Make your first measurement

From a checkout with `uv` installed, compare two prompts at batch sizes one and four. The fake backend generates deterministic token IDs without a model download.

```bash
uv sync --frozen --group dev
uv run mbi run --backend fake --batch-sizes 1,4 --slots 0 --limit 2 --max-tokens 4 --out runs/first/stock.jsonl
uv run mbi report runs/first/stock.jsonl --report runs/first/stock.md
```

Open `runs/first/stock.md`. Both larger-batch sequences match their batch-one references. Each pair represents one prompt in slot zero.

Now make the second generated token differ in the larger batch. The index of the first token is zero.

```bash
uv run mbi run --backend fake --batch-sizes 1,4 --slots 0 --limit 2 --max-tokens 4 --diverge-at 1 --out runs/first/changed.jsonl
uv run mbi report runs/first/changed.jsonl --report runs/first/changed.md
```

The second report counts zero identical sequences out of two and shows first divergence at index one. Both runs record the sampling settings and corpus checksum on the first line of the JSONL file. [Run file reference](../reference/run-schema.md)
