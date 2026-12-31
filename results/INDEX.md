# Rebuild the published tables

Run from the repository root with Python 3.12 and uv. All commands below
use saved inputs. They require neither model weights nor a Metal device.

```sh
uv sync --frozen --group dev
make check-results
make reproduce
```

All measurement inputs are in the checkout. No data download is required.
`make check-results` compares the rebuilt reports with the committed Markdown and SVG
without writing it. `make reproduce` updates changed reports in place.
Both check the [SHA-256 digests](sources.sha256) before using any input.
A missing measurement or a changed digest stops the rebuild. Review the
source run and update its digest explicitly when replacing a measurement.
The rebuild never updates digests.

The same two commands cover every table listed here. Follow the measurement
links for the hardware, version and live rerun instructions. Rebuilding
recovers the published statistics from the samples or aggregates that were
saved. It cannot establish that a new device produces the same bits or costs.

## Performance history

The [M2 Max summary](history/m2-max.json) combines the verified baseline
counts with the three independently recorded worker schedules. Run
`make check-docs` and open `.cache/doc-site/dashboard/index.html` to
see the charts. `make check-results` verifies the summary against the
archives, and `make reproduce` rebuilds it.

## Apple Silicon baseline

The [checkpoint comparison, length breakdown, 512-token boundary and
versions](baseline-2027-01/README.md), [summary and repeat control](baseline-2027-01/summary.md),
and [972 individual cells](baseline-2027-01/sweep-report.md) use the
[workload summary](baseline-2027-01/summary.json) and
[per-cell counts and gaps](baseline-2027-01/sweep-report.json.gz).
The [baseline recipe](baseline-2027-01/README.md#rebuild-the-reports-on-cpu)
also checks both detailed reports independently of the other studies.

## Policy training

The [200-step training example](../docs/tutorials/rl-on-a-mac.md) uses the
[sampled actions and scores](rl-training-m2-max.json.gz) to rebuild its
reward and importance-ratio curves on CPU.

## Greedy generation

- [Model families](families-m2-max.md) uses [first differences per request](families-m2-max.json)
  to compare batch sizes and check for changes to the solo answers.
- [Prefix reuse](kv-reuse-m2-max.md) compares cold requests and two ways to fill
  the same cache blocks using [per-request differences](kv-reuse-m2-max.json).
- [Sampler and full-sequence scores](rl-parity-m2-max.md) use the
  [MLX-LM parity measurements](rl-parity-m2-max.json) and
  100-prompt forward comparisons ([4-bit](rl-forward-m2-max-4bit.json.gz),
  [8-bit](rl-forward-m2-max-8bit.json.gz)).
- [First changed token and block-zero differences](../docs/blog/finding-nondeterminism.md)
  use the short worker runs below and the [p003 traces](bisect-p003-m2-max.json).
- [Worker subsets](worker-ablation/README.md) uses the four recorded runs for
  each of the [short prompts](../data/prompts.jsonl) and the
  [512-token prompts](worker-ablation/512.jsonl.gz). Both comparisons check
  the corpus digest in each run manifest before counting agreements.
- [Speculative verification](spec-decode-m2-max.md) compares greedy output
  with plain decoding using [token digests and accepted draft counts](spec-decode-m2-max.json).
- [Staggered arrivals](staggered-m2-max.md) uses the
  [200 recorded worker traces](staggered-m2-max.jsonl.gz) for same-budget
  token agreement, prefill chunk counts and shared decode steps.

- [Acceptance](acceptance/README.md) uses [stock](acceptance/off.jsonl.gz)
  and [fixed](acceptance/on.jsonl.gz) runs for token and score agreement,
  Wilson intervals and the one-based divergence histogram. The cost
  comparison also uses the [cached decode study](projection-cost-m2-max-mlx-0.32.5.json.gz).
- [Projection schedules](projection-schedules/README.md) uses those runs,
  the [32-row worker](projection-schedules/tile32.jsonl.gz) and the
  [schedule archive](projection-schedules/decode-schedules.json.gz) for
  generation time, cached decode and tied readout. The 32-row trial
  references the 16-row outputs and stores its own timing overrides.
- [Projection ablation](README.md#mlx-lm-projection-ablation-on-m2-max)
  uses the [recorded token IDs and scores](projection-ablation-m2-max-mlx-0.32.4.json.gz).
- [Cached decode](README.md#cached-decode-cost-on-m2-max) and the
  [full cost and layer tables](projection-cost-m2-max-mlx-0.32.5.md)
  use [paired samples and layer counts](projection-cost-m2-max-mlx-0.32.5.json.gz).

## Operators

The [chip matrix](chip-matrix/README.md) separates batch drift on one Mac
from disagreement across Macs. It uses [M2 Max](chip-matrix/m2-max.json)
and [virtual device](chip-matrix/m1-virtual.json) digests from fixed dense
and paged decode inputs.

- [Qwen sparse attention](qsa-m2-max.md) uses the [QSA launches](qsa-m2-max.json)
  for both the split-count comparison and the BF16 example against FP64.
- [Affine dispatch](README.md#operators) uses the [QMM sweep](qmm-m2-max-mlx-0.32.4.json.gz).
- The [weight-only matrix](quant-formats-m2-max.md) uses the
  [per-format counts](quant-formats-m2-max.json.gz).
- [Dense dispatch](README.md#dense-matmul-on-m2-max) uses the [dense sweep](dense-m2-max-mlx-0.32.4.json.gz).
- [Fixed dense matmul](locked-matmul-m2-max-mlx-0.32.4.md) uses
  [row comparisons and per-arm latency medians](locked-matmul-m2-max-mlx-0.32.4.json.gz).
- [Row operators](row-ops-m2-max-mlx-0.32.4.md) use the [row sweep](row-ops-m2-max-mlx-0.32.4.json.gz).
- [Scaled dot-product attention](sdpa-m2-max-mlx-0.32.4.md) uses the
  [attention sweep](sdpa-m2-max-mlx-0.32.4.json.gz).
- [Fixed paged decode](README.md#fixed-partition-decode-on-m2-max)
  uses the [native and fixed timings](fixed-paged-decode-m2-max-v0.34.0.json.gz).
- The optional MLX patches report [dense](../patches/mlx-7666ea5-invariant-dense.md)
  and [affine](../patches/mlx-7666ea5-invariant-qmm.md) dispatch costs
  from separate [dense pairs](mlx-invariant-dense-m2-max-7666ea5.json.gz)
  and [affine pairs](mlx-invariant-qmm-m2-max-7666ea5.json.gz).

## Prefill

- [Fresh-cache timings](README.md#masked-prefill-width-and-live-kv-caches-on-metal)
  use the [native prefill samples](prefill-metal-m2-max-mlx-0.32.4.json.gz).
- [Live cache agreement and throughput](README.md#holding-prefill-projections-and-short-attention-widths-fixed)
  use the [four prefill configurations](prefill-fixed-m2-max-mlx-0.32.5.json.gz).
- [First differing operations](README.md#first-differing-prefill-operations-on-m2-max)
  use the [recorded layer taps](bisect-ops-m2-max-mlx-0.32.5.json.gz).

## Templates and control

The two batch and slot worksheets and the operator worksheet in the
[results template](README.md) are for new runs. They contain no measured
results. CI also rebuilds a [fake-backend control](../tests/fixtures/fake-v1-1.md)
from a [fixed JSONL fixture](../tests/fixtures/fake-v1-1.jsonl) with a known
divergence. The control tests the report path without a model.
