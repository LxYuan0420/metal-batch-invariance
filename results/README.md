# Results template

CI writes kernel numbers to the job log and to a temporary `results/ci-bench.json` artifact. Numbers below this heading are for a machine you control. The directory is otherwise gitignored.

Copy this block once per machine and fill it from `mbi report` and `mbi bench`.

## Machine

- Chip and memory:
- macOS:
- Date:
- mlx:
- mlx-lm:
- vllm:
- vllm-metal:
- Manifest SHA-256 of `data/prompts.jsonl`:

## End to end

Command:

```bash
uv run mbi run --backend mlx-lm --model MODEL --batch-sizes 1,2,4,8,16,32,64 --slots 0,mid,last --max-tokens 64 --out runs/model.jsonl
uv run mbi report runs/model.jsonl --report runs/model.md --json runs/model.json --plots runs/model
```

| Batch | Slot | Identical | First divergence min / median | Max abs logprob | Tokens/s | Latency vs batch 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 100/100 |  |  |  | 1.00 |
| 32 | 0 |  |  |  |  |  |

Flag on, same command with `VLLM_BATCH_INVARIANT=1`:

| Batch | Slot | Identical | Slowdown vs flag off |
| --- | --- | --- | --- |
| 32 | 0 |  |  |

## Operators

`uv run mbi bench --out results/ops.json`

| Op | Shape swept | Stock bitwise vs M=1 | Invariant bitwise vs M=1 | Slowdown |
| --- | --- | --- | --- | --- |
| quantized matmul, tile 16 |  |  |  |  |
| dense locked |  |  |  |  |
| dense tiled |  |  |  |  |
| paged decode, split 512 |  |  |  |  |
| rmsnorm |  |  |  |  |
| softmax |  |  |  |  |

## Bisect

First diverging block, flag off, and the same run flag on:

```text
prompt index:
batch size:
first layer flag off:
first layer flag on:
```
