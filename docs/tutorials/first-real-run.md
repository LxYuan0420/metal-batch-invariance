---
quadrant: tutorial
---

# Run a local model on a Mac

Use an Apple Silicon Mac and a local text-generation checkpoint that MLX-LM can load. The model directory must contain its tokenizer. From the repository root, install the locked Metal and development dependencies and confirm the device is available.

```bash
uv sync --frozen --extra metal --group dev
MBI_REQUIRE_METAL=1 uv run python -c 'from mbi.metal_probe import metal_status; print(metal_status()[1])'
```

Set `MODEL` to your checkpoint directory. Run two short greedy generations at each batch size, with each target in slot zero.

```bash
MODEL=/path/to/local-mlx-checkpoint
uv run mbi run --backend mlx-lm --model "$MODEL" --batch-sizes 1,2 --slots 0 --limit 2 --max-tokens 4 --out runs/first-mac/run.jsonl
uv run mbi report runs/first-mac/run.jsonl --report runs/first-mac/report.md --json runs/first-mac/report.json
```

Open the Markdown report. Read the identical sequence count and the largest chosen-token logprob gap. Two identical sequences can still have different logprobs. The outcome depends on the checkpoint, chip and library versions. The manifest records that context. [Backend support](../reference/backend-support.md)
