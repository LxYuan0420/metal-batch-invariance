# Results template

CI writes kernel numbers to the job log and to a temporary `results/ci-bench.json` artifact. Numbers below this heading are for a machine you control. The measured QMM sweep is linked under Operators. Other generated runs stay local.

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

On an Apple M2 Max with 32 GiB of unified memory (macOS 27.2.1, MLX and
MLX-Metal 0.32.4), the stock quantized matmul first differed from its M=1
result at the following row counts. Each projection covers 12 combinations
of bit width, group size and activation dtype. The last column gives their
range of mismatch fractions at that first M.

| K × N | First M with a mismatch | MLX vector limit | Output words differing at that M |
| --- | ---: | ---: | ---: |
| 2048 × 2048 | 14 | 14 | 38.2–44.0% |
| 4096 × 4096 | 10 | 10 | 37.1–41.8% |
| 4096 × 11008 | 6 | 6 | 38.4–42.2% |

The measurement covered every M from 1 through 256. The compressed JSON
contains all 9,216 comparisons, including the counts for each probe slot,
random seeds, GPU architecture and release-tag SHA.
[Full table](qmm-m2-max-mlx-0.32.4.json.gz) · [Mismatch plot](qmm-m2-max-mlx-0.32.4.png) · [Method](../docs/SPEC.md#quantized-matmul-dispatch-sweep)

To reproduce this measurement from the repository root on the same hardware:

```bash
uv run --isolated --no-project --python 3.12.7 --with mlx==0.32.4 \
  --with numpy==2.5.5 --with matplotlib==3.11.2 python -m mbi bench \
  --op quantized_matmul --m-range 1:256 --out runs/qmm.json
```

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
