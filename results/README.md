# Results template

[Rebuild the tables from verified inputs](INDEX.md) with `make reproduce`.
[Trace a changed token](../docs/blog/finding-nondeterminism.md) from a mixed batch to individual operations.

CI writes kernel numbers to the job log and to a temporary `results/ci-bench.json` artifact. Numbers below this heading are for a machine you control. The measured quantized and dense matmul sweeps are linked under Operators. Other generated runs stay local.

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

### Offline engine acceptance on M2 Max

With a 4-bit Qwen2.5-0.5B checkpoint, batch 32 matched solo generation
on 82/100 prompts with stock operations and 100/100 with fixed QMM and
paged decode. The flag changed 11 solo answers. Across all 100 batched
calls, the 16-row schedule took 1.730× as long as stock. The
[32-row worker](projection-schedules/README.md) reduced this to 1.311×
and retained all 100 matches.
[Manifests, first differing tokens and paired timings](acceptance/README.md)

### MLX-LM projection ablation on M2 Max

For each of the 100 bundled prompts, compare the eight greedy tokens
generated alone with the same prompt at slot 31 of a batch of 32. Each
setting uses its own singleton reference. The checkpoint has only affine
quantized projections, including its tied vocabulary head.

| Projection | Identical sequences | First differing token (one-based) | Max absolute logprob gap, first / all |
| --- | ---: | --- | ---: |
| Stock | 98/100 | `p006` at 2, `p058` at 6 | 0.03125 / 1.016 |
| Fixed 16-row QMM | 98/100 | `p041` at 6, `p055` at 5 | 0.03125 / 2.211 |

The two settings agreed on all 100 standalone token sequences. Fixed
QMM resolved both stock failures and introduced two others. Neither
setting was sufficient for this workload. The maximum gap includes
positions after a token changed. Attention, normalization and sampling
remained stock.

The run used MLX 0.32.4 and MLX-LM `0.32.3.dev12+g4cfc64784`.
Set `MODEL` to a local copy of `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
at revision `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`.

```bash
uv run --extra metal mbi ablate --model "$MODEL" --ops all \
  --batch-size 32 --slot 31 --max-tokens 8 --out runs/ablate
```

The [comparison data](projection-ablation-m2-max-mlx-0.32.4.json.gz)
include both manifests, the checkpoint revision, token IDs and chosen
logprobs. The public model ID replaces the local path. Use the command
above to generate replayable JSONL files on your machine.

### Cached decode cost on M2 Max

The 4-bit Qwen2.5-0.5B checkpoint above made 169 projection calls per
step, including the tied vocabulary head. The fixed path used 16-row
tiles. Both arms started from fresh stock prefill caches. Each measured ratio
is the median of seven paired measurements at that batch size.

| Batch | Predicted ratio | Measured ratio | Measured minus predicted |
| ---: | ---: | ---: | ---: |
| 1 | 2.220× | 2.278× | +0.058× |
| 2 | 1.877× | 1.735× | -0.141× |
| 8 | 1.592× | 1.602× | +0.011× |
| 32 | 1.224× | 1.375× | +0.152× |

The measured cost covers one MLX-LM generation step. It excludes prefill,
request scheduling and model loading. Larger batches use the first N
prompts in the corpus, so the lengths in the batch also change.
[Projection timings](projection-cost-m2-max-mlx-0.32.5.md) · [Plot](projection-cost-m2-max-mlx-0.32.5.png) · [Samples and layer counts](projection-cost-m2-max-mlx-0.32.5.json.gz)

Use MLX 0.32.5 and MLX-LM 0.32.2 with the same checkpoint revision.

```bash
uv run --extra metal mbi bench --compare-invariant --model "$MODEL" \
  --batch-sizes 1,2,8,32 --repeats 7 --out runs/cost.json
```

The [projection schedule study](projection-schedules/README.md) compares
16-row and 32-row tiles, two ways to share packed weights and the cost
of a full engine run. It also tests whether a schedule can change with
the batch size without changing the reference.

## Operators

- [MLX opt-in affine QMM dispatch on M2 Max](../patches/mlx-7666ea5-invariant-qmm.md)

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
[Full table](qmm-m2-max-mlx-0.32.4.json.gz) · [Mismatch plot](qmm-m2-max-mlx-0.32.4.png) · [Method](../docs/SPEC.md#quantized-matmul-dispatch-sweep) · [Dispatch explanation and standalone reproducer](../docs/explanation/rca-quantized-matmul.md)

To reproduce this measurement from the repository root on the same hardware:

```bash
uv run --isolated --no-project --python 3.12.7 --with mlx==0.32.4 \
  --with numpy==2.5.5 --with matplotlib==3.11.2 python -m mbi bench \
  --op quantized_matmul --m-range 1:256 --out runs/qmm.json
```

### Dense matmul on M2 Max

- [MLX opt-in dense matmul dispatch on M2 Max](../patches/mlx-7666ea5-invariant-dense.md)

For each shape, the benchmark compares every output row with the same input
projected alone. On this M2 Max with MLX 0.32.4, 8,070 of 8,192 stock
shapes had at least one differing output word. The path names come from the
pinned source rules. Wide GEMV requires GPU generation 15 or later. The M2
Max reports generation 14.

| Output dtype | Predicted family | Differing shapes / tested | Differing rows / tested | Differing words / tested |
| --- | --- | ---: | ---: | ---: |
| float16 | `gemv` | 0 / 16 | 0 / 16 | 0 / 154,624 |
| float16 | `split_k` | 2,039 / 2,039 | 216,390 / 246,775 | 1,682,504 / 337,100,800 |
| float16 | `gemm` | 2,041 / 2,041 | 278,843 / 279,545 | 21,927,320 / 4,749,255,680 |
| bfloat16 | `gemv` | 0 / 16 | 0 / 16 | 0 / 154,624 |
| bfloat16 | `split_k` | 1,965 / 2,039 | 50,329 / 246,775 | 69,862 / 337,100,800 |
| bfloat16 | `gemm` | 2,025 / 2,041 | 182,923 / 279,545 | 869,781 / 4,749,255,680 |

The compressed JSON records the shape, predicted path, equality flag, and
mismatching row and word counts for each comparison. No locked replacement
was registered for this run, so its comparison fields are null.
[Full dense table](dense-m2-max-mlx-0.32.4.json.gz) · [Method](../docs/SPEC.md#dense-matmul-dispatch-sweep)

The fixed-order kernel matched its own single-row output across all 8,192
shapes. Stock MLX differed on 8,070. A second test moved one input between
the first, middle and last rows. All 24,480 distinct placements matched
the fixed-order singleton bit for bit.

The median fixed-order to stock latency ratio across the 32 combinations
of K, N and dtype was 3.06× at M=1, 17.88× at M=32 and 44.42× at M=256.
Use this sequential reduction as a correctness reference. The timings
cover one dense projection and exclude model loading and decoding.
[Paired timings](locked-matmul-m2-max-mlx-0.32.4.md) · [Per-shape counts](locked-matmul-m2-max-mlx-0.32.4.json.gz)

Reproduce the row comparisons and the three timed sizes on Metal.

```bash
uv run --isolated --no-project --python 3.12.7 --with mlx==0.32.4 \
  --with numpy==2.5.5 python -m mbi bench --op matmul --compare-locked --out runs/dense.json
for m in 1 32 256; do
  uv run --isolated --no-project --python 3.12.7 --with mlx==0.32.4 \
    --with numpy==2.5.5 python -m mbi bench --op matmul --compare-locked \
    --m-range "$m:$m" --repeats 7 --out "runs/dense-$m.json"
done
```

### Scaled dot-product attention on M2 Max

Stock fp16 attention matched the single-row reference in all 864 measured
conditions on MLX 0.32.4. This includes decode and prefill at 512 and 513
tokens, causal and 128-token sliding masks, and batch sizes up to 32.
Across 9,072 row comparisons, all 1,013,935,104 output words matched.
[Results by length, mask and head shape](sdpa-m2-max-mlx-0.32.4.md) · [Per-row counts](sdpa-m2-max-mlx-0.32.4.json.gz)

### Masked prefill width on MLX CPU

The fixed-length Metal sweep above varied batch size. This separate CPU
control holds the batch at three rows and keeps the nine live query, key
and value vectors unchanged. It extends an axis to 16 positions and masks
the extra keys. Each of ten seeds contributes 24,192 live fp16 words
(three rows, 14 query heads, nine positions and 64 channels). Two KV heads
serve seven query heads each.

On an M2 Max with MLX 0.32.4 and NumPy 2.5.5, widening the KV axis changed
13 of 241,920 words. Widening only the query axis changed four, and widening
both changed 15. Switching the masked KV contents from zero to seven at
the same physical width changed zero words.

The first three bundled prompts also exercise the actual MLX-LM cache.
The last prompt token starts decode, leaving 15, 9 and 16 tokens in the
three prefixes. In the 4-bit Qwen2.5-0.5B-Instruct CPU run, the two shorter
rows first differed from their own solo cache at layer 1 (zero-based).
The longest row matched throughout. A cache mismatch can start upstream
of attention. The width control isolates the attention call.

[Counts, runtime and checkpoint revision](prefill-cpu-m2-max-mlx-0.32.4.json)

Run the control without a checkpoint, then compare a local model.

```bash
uv run --extra metal python -m examples.bench_prefill --cpu
uv run --extra metal python -m examples.bench_prefill --cpu \
  --model "$MODEL" --batch-size 3 --limit 3
```

### Masked prefill width and live KV caches on Metal

On the same M2 Max, padding from 9 to 16 positions on Metal preserved
every live fp16 word. All 241,920 words matched in each of the four
comparisons using the same ten seeds, shapes and masks as the CPU control.

The full model gave a different result. **All 100 prompts had at least one
cache difference** when prefilled in 25 mixed-length groups of four, compared
with fresh single-prompt caches. The comparison used the stock 4-bit
Qwen2.5-0.5B-Instruct checkpoint at `a5339a4` with MLX and MLX-Metal 0.32.4
and MLX-LM `4cfc64784`. It excluded padding and the final token reserved
for decode. Across 24 layers, 6,554,769 of 9,744,384 key words and
7,632,175 of 9,744,384 value words differed.

For 67 prompts the first difference was in layer 0. The other 33 first
differed in layer 1. Qwen2 writes each layer's keys and values before
computing that layer's attention output. Changing the attention reduction
alone cannot prevent a layer 0 cache difference. The follow-up below isolates projections and
short-query attention dispatch.

A separate stock timing run used equal-length prefixes and fresh caches.
Throughput counts all prefilled tokens in the batch. The range shows the
shortest and longest of seven synchronized calls after one warmup.

| Tokens per row | Batch | Median (ms) | Range (ms) | Tokens per second |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 482.870 | 336.409–496.911 | 1060.3 |
| 512 | 4 | 1375.925 | 990.631–1859.074 | 1488.5 |
| 2048 | 1 | 1629.215 | 1532.991–1711.958 | 1257.0 |
| 2048 | 4 | 5586.870 | 4918.972–6563.466 | 1466.3 |

Each sample includes cache creation and MLX-LM prompt processing.
Tokenization, cache comparison and decode are outside the timer.
The cache check requires nonrotating MLX-LM batch KV caches.

[Per-seed controls, cache counts, timings and revisions](prefill-metal-m2-max-mlx-0.32.4.json.gz)

To repeat the Metal run, set `MODEL` to the local checkpoint directory.

```bash
uv run --extra metal python -m examples.bench_prefill --model "$MODEL" --timing
```

### Holding prefill projections and short attention widths fixed

On an M2 Max, all 100 logical caches matched their own solo runs with
both controls on. This repeat used MLX and MLX-Metal 0.32.5, MLX-LM
0.32.2 and the same 4-bit Qwen2.5-0.5B-Instruct snapshot (`a5339a4`).
Each arm compared the same 25 groups of four consecutive prompts with
fresh solo executions in that arm. Each K and V column covers 9,744,384
live words across 24 layers. Padding and the final token reserved for
decode were excluded.

| Fixed projections | Minimum width 9 | Equal caches | Unequal K words | Unequal V words |
| --- | --- | ---: | ---: | ---: |
| Off | Off | 0/100 | 6,586,511 | 7,661,771 |
| Off | On | 0/100 | 6,560,002 | 7,646,118 |
| On | Off | 92/100 | 143,640 | 150,215 |
| On | On | 100/100 | 0 | 0 |

The fixed 16-row affine projection removed every layer 0 mismatch.
The remaining eight prefixes had seven or eight tokens. Each first
differed in layer 1. In the MLX 0.32.5 source, Metal SDPA can select
a vector path through eight queries. A longer neighbor puts these
prefixes on the full attention path.

To isolate that boundary, we held the live Q, K and V values fixed
and widened the physical query span to 16. At eight live positions,
76,140 of 215,040 fp16 words changed. At nine, all 241,920 matched.
Widening just K and V or changing the masked contents changed zero words
at either width. These controls use ten seeds and 14 query heads,
two KV heads and head dimension 64.

`--pad-short` right-pads a short prefill batch to nine tokens and uses
MLX-LM's cache finalization to restore each logical length and offset.
This leaves RoPE and the attention kernel unchanged. The comparison
covers fresh, nonrotating batch KV caches in a single prefill step.
It does not fix a short tail of chunked prefill, establish decode
identity or change generation defaults.

#### Fresh-cache throughput

The stock and combined arms used the same checkpoint and equal-length
prefixes. Each entry reports total tokens per second from the median
of seven synchronized calls after one warmup. The ratio divides combined
latency by stock latency. Both lengths exceed nine, so the minimum width
adds no tokens here. These timings measure the projection cost.

| Tokens per row | Batch | Stock tokens/s | Combined tokens/s | Latency ratio |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 8995.3 | 4683.6 | 1.92× |
| 512 | 4 | 10010.0 | 4923.4 | 2.03× |
| 2048 | 1 | 8317.6 | 4483.7 | 1.86× |
| 2048 | 4 | 8962.6 | 4383.1 | 2.04× |

[Per-prompt cache counts, isolated controls and timing samples](prefill-fixed-m2-max-mlx-0.32.5.json.gz)

Run the command below with either flag, both or neither to reproduce
the four cache comparisons. Add `--timing` to measure throughput.

```bash
uv run --extra metal python -m examples.bench_prefill --model "$MODEL" --fixed-projections --pad-short
```

### Qwen sparse attention on M2 Max

With two decode requests, a longer neighbor changed eight FP16 values
and one BF16 value in the same target. Holding the KV split count fixed
restored all 4,096 values in each dtype.
[Reproduce the comparison without a checkpoint](qsa-m2-max.md)

### Native paged decode on M2 Max

At 512 tokens, every batched result matched its single-request output. From
513 through 4,096 tokens, all rows in batches of 32 and 64 differed, and
the smaller batches still matched. This held for both 16- and 32-token KV
blocks. In the 20 differing cells, the vLLM-Metal 0.34.0 native diagnostic
reported a 512-token partition for solo decode and one unsplit launch for
the batch. The measured device reported 30 GPU cores and a minimum decode
grid of 240 threadgroups.

Of 126 cells, 20 changed, covering 960 mismatching request rows. The heatmap
labels show the batched and solo partition counts for each cell.
[Partition heatmap](paged-decode-m2-max-v0.34.0.png) · [Native dispatch and row results](paged-decode-m2-max-v0.34.0.json.gz) · [Method](../docs/SPEC.md#native-paged-attention-decode)

### Fixed-partition decode on M2 Max

The 513-token stock case changed output words at batch 18. With fixed
512-token partitions, each row matched its solo result bit for bit
across batch sizes 1–64 and mixed lengths in the fp16 and bf16 tests.
The latency comparison used fp16, 14 query heads, two KV heads, a head
dimension of 64 and 16-token pages. The native path used vLLM-Metal
0.34.0 with MLX and MLX-Metal 0.32.4 on a 30-core GPU.

Each row uses the same resident fp16 pages and alternates which implementation
runs first. Times are medians over 12 synchronized calls per implementation
after two warmups. The last column takes the median of the 12 paired ratios.
A ratio above one means fixed decode took longer.

| Batch | Tokens | Native (ms) | Fixed (ms) | Fixed / native |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.3286 | 0.3649 | 1.122 |
| 1 | 2048 | 0.3308 | 0.3954 | 1.166 |
| 1 | 4096 | 0.3853 | 0.4260 | 1.111 |
| 8 | 512 | 0.3427 | 0.4047 | 1.187 |
| 8 | 2048 | 0.5863 | 0.8374 | 1.435 |
| 8 | 4096 | 0.9057 | 1.3791 | 1.507 |
| 32 | 512 | 0.5704 | 0.8439 | 1.473 |
| 32 | 2048 | 1.3676 | 1.6134 | 1.270 |
| 32 | 4096 | 1.6291 | 2.1360 | 1.291 |
| 64 | 512 | 0.8844 | 1.3809 | 1.518 |
| 64 | 2048 | 1.5341 | 2.1315 | 1.376 |
| 64 | 4096 | 3.0852 | 3.9547 | 1.279 |

The ratios describe one decode operation, excluding page preparation
and compilation. They do not measure serving throughput.
[Raw samples, runtime and source hashes](fixed-paged-decode-m2-max-v0.34.0.json.gz) · [Method and port plan](../docs/explanation/fixed-paged-decode.md)

### Row-wise operators and vocabulary projection on M2 Max

On MLX 0.32.4, RMSNorm, softmax, RoPE and embedding lookups each matched all
1,096,704 output words compared across the sampled first, middle and last
rows. These measurements found no need for a replacement kernel on the
tested shapes. The tied vocabulary projection differed at two rows in all
eight hidden-width and dtype combinations. In total, 20,108 of its 9,216,000
compared words changed.

[Verdicts by operator, width and dtype](row-ops-m2-max-mlx-0.32.4.md) · [Per-slot measurements](row-ops-m2-max-mlx-0.32.4.json.gz)

### Other operator measurements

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

### First differing prefill operations on M2 Max

The stock MLX-LM prefill ran prompt `p000` alone and at slot 0 in a batch
of 32. Each tap reads the same prompt's last real token. The run used
MLX and MLX Metal 0.32.5 and MLX-LM 0.32.2.

| Checkpoint | Activation | Probe tokens / padded batch width | First differing tap | Max absolute gap at that tap | Taps compared |
| --- | --- | ---: | --- | ---: | ---: |
| Qwen2.5-0.5B-Instruct-4bit | fp16 | 16 / 117 | `layers.0.self_attn.attention_output` | 0.00000762939453125 | 240 |
| SmolLM2-135M-Instruct (Llama) | bf16 | 17 / 120 | `layers.1.self_attn.attention_output` | 0.00390625 | 300 |

The attention tap reads the input to the output projection. Earlier tokens'
keys and values can affect this tap even when the final token's projections
match. Isolating a kernel requires comparing the complete operands presented
to it. The archive contains both checkpoint revisions, the prompt checksum,
and the ordered equality and distance measurements.
[Per-operation results](bisect-ops-m2-max-mlx-0.32.5.json.gz)

With `MODEL` set to a local snapshot of the recorded checkpoint, run

```bash
mbi bisect --backend mlx-lm --model "$MODEL" --granularity op \
  --prompts data/prompts.jsonl --prompt-index 0 --batch-size 32 --slot 0 \
  --tol 0 --out runs/bisect-op.json
```

### Engine and standalone prefill on M2 Max

On Qwen2.5-0.5B-Instruct-4bit at `a5339a4`, the first difference between
a single request and slot 0 of a 32-request batch appeared at **block 0**
in both MLX-LM and vLLM-Metal. Each path compared the last real token
of `p000` at zero tolerance. All 807 input IDs in the 32 prompts agreed
between tokenizers, including the target's 16 tokens.

MLX-LM padded on the right. The engine packed the prompts into one sequence
and used paged attention. The worker observed all 32 requests together in
the target's final prefill. A difference at the same block does not identify
the operation responsible.

The run used MLX 0.32.4, MLX-LM `4cfc64784` and vLLM-Metal 0.34.0 with
a 2 GiB KV cache budget, a 2,112-token context limit and prefix caching
disabled. The launcher set the budget and context limit at engine construction.
[Both reports and runtime details](bisect-engine-m2-max-v0.34.0.json) · [Commands and interpretation](../docs/SPEC.md#layer-bisect)
