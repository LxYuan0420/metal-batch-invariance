# metal-batch-invariance

Measure, locate, and remove batch-size nondeterminism in vllm-metal (vLLM on Apple Silicon through MLX).

The same prompt, decoded greedily, can emit different tokens at batch size 1 and batch size 32. This repository measures that difference, isolates stock operators and provides a flag-gated greedy sampler for MLX-LM.

Start with the [measurement guide](docs/index.md) or [run your first CPU experiment](docs/tutorials/getting-started.md).

See the [API stability policy](docs/reference/api-stability.md) for supported commands, Python imports and the run-file compatibility rules.

## The problem

Greedy decoding is a function of the logits. On Metal, several kernels choose their implementation from the shape of the batch. A kernel switch can change the reduction order and move a logit by a few ulps. When two candidate tokens are close, their order can flip. Later steps then decode from different token histories, even if individual token IDs match again.

A control reported on [vllm-project/vllm-metal#1233](https://github.com/vllm-project/vllm-metal/issues/1233) is the concrete observation: a greedy request run alone and the same request inside a mixed batch diverged at token 46, with the note that the logits are not batch-invariant. The sampling change in that issue is not the cause. The greedy control still moved.

On an Apple M2 Max, Qwen2.5-3B-Instruct with 4-bit weights changed its generated
tokens for 2 of 10 prompts when submitted in a batch of 32 instead of alone.
The inputs were 128 tokens long and the target occupied slot zero.
[Apple Silicon baseline and checkpoint comparisons](results/baseline-2027-01/README.md#batch-32-against-batch-1)

## Why it matters

- Reinforcement learning that computes logprobs in one process and samples in another assumes the two agree. A batch-dependent logit breaks importance weights.
- An evaluation that sometimes runs at batch 1 and sometimes at batch 32 is not a single number.
- A bug that appears only inside a large batch is miserable to bisect if the tokens have already wandered off.

## Prior art

- Upstream vLLM tracks batch invariance in [vllm-project/vllm#27433](https://github.com/vllm-project/vllm/issues/27433) and ships it behind `VLLM_BATCH_INVARIANT=1`. The design disables kernels whose numerics depend on batch shape. It covers NVIDIA, AMD, and XPU, not Metal. See the [batch invariance docs](https://docs.vllm.ai/en/stable/features/batch_invariance/).
- Thinking Machines, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), is the write-up that work follows: most of the nondeterminism is reduction order inside kernels selected by shape, not random seeds.
- [ml-explore/mlx#4819](https://github.com/ml-explore/mlx/issues/4819) shows quantized matmul flipping tokens because the Metal dispatch picks `qmv`, `qmv_wide`, or a split-K kernel from the row count M. A fixed tile size makes a row match the same row run alone.

## Suspected sources on Metal

The [backend support matrix](docs/reference/backend-support.md) lists the measurements available today.

1. **Quantized matmul.** The stock Metal dispatch can change with M. On the measured M2 Max, a 2048 × 2048 projection first changed output bits at 14 rows. The threshold depends on the shape and chip. [Operator results](results/README.md#operators)
2. **Dense matmul.** Changing M can select a different reduction over K. The quick benchmark compares stock rows with their solo outputs. A sequential CPU reference provides an independent accuracy check.
3. **Attention.** The quick benchmark gathers K/V from pages and measures MLX attention. In [Qwen sparse attention](results/qsa-m2-max.md), changing a neighbor’s length at batch size two changed the target output. Forcing the target’s partition count changed a short neighbor. Grouping rows by their own solo counts preserved every tested row.
4. **RMSNorm and softmax.** Row reductions are additional candidates for operator-level measurement.

## Plan

1. Measure. Fixed prompts, greedy decoding, batch-size sweep, slot sweep, logprobs, latency.
2. Bisect. First transformer block whose hidden state moves past a tolerance.
3. Fix behind `VLLM_BATCH_INVARIANT=1`, the same variable upstream vLLM uses, so a Metal plugin and a CUDA build read one switch.
4. Propose the mode upstream, in a note aimed at vllm-metal and at the MLX dispatch rules.

```mermaid
flowchart LR
  subgraph measure [Measure]
    prompts[Prompt set and checksum]
    runner[Runner]
    prompts --> runner
    runner --> fake[Fake backend]
    runner --> mlxlm[mlx-lm backend]
    runner --> vllmm[vllm-metal backend]
    runner --> jsonl[JSONL plus manifest]
  end
  jsonl --> report[Metrics, Markdown, JSON, plots]
  mlxlm --> bisect[Layer bisect]
  subgraph fix [Fix]
    kernels[Invariant Metal kernels]
    flag["VLLM_BATCH_INVARIANT=1"]
    kernels --> flag
    flag --> mlxlm
    flag --> vllmm
  end
  kernels --> bench[Op microbenchmarks]
```

## Quickstart

```bash
uv sync --group dev
uv run mbi run --backend fake --batch-sizes 1,32 --slots 0,mid,last --limit 8 --out runs/fake.jsonl
uv run mbi report runs/fake.jsonl --report runs/fake.md --plots runs/fake
```

### Measure the cost of invariant sampling

```bash
uv run --extra metal mbi perf --backend mlx-lm --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --compare --batch-sizes 1,8,32 --max-tokens 16 --warmups 2 --repeats 9 \
  --out runs/perf.json --report runs/perf.md --plot runs/slowdown.png
```

Each pair uses the same batch of prompts. Mode order alternates after each pair.
The JSON includes each timed trial, the number of emitted tokens, and the installed
operations. The table reports latency percentiles, IQR, and aggregate output tokens/s.
The slowdown is the median paired on/off latency ratio. Its 95% interval uses
observed ratios as endpoints, with ranks chosen from the exact binomial distribution.
It needs at least six measured pairs per batch size and assumes independent pairs
from a stable workload. Warm-ups run separately for each mode and size.

MLX-LM's first-token time ends when the first non-stop output token reaches the
host. Peak memory is the process's MLX allocator high-water mark for the call,
including resident model weights. Unsupported observations appear as `null` in JSON.
Use `--mode off` or `--mode on` for a single mode. Fake comparisons exercise the
reporting path with zero installed operations.

For [eligible vLLM-Metal workers](docs/reference/invariant-mode.md#offline-vllm-metal-workers),
leave `VLLM_BATCH_INVARIANT` unset and use `--compare`. Each pair starts one
worker per mode, one at a time. Each worker warms up and times one batch
of each requested size before shutdown. The first pair starts with mode on.
Startup and shutdown add wall time outside the reported latency. The on
measurement requires worker-confirmed replacements and refuses a stock fallback.

```bash
mbi perf --backend vllm-metal --model "$MODEL" --compare \
  --batch-sizes 32 --max-tokens 64 --out runs/paired.json
```

On a Mac, after `uv sync --group dev --extra metal`:

```bash
uv run mbi bench --out results/ops.json
uv run mbi bench --op matmul --out results/dense.json
uv run mbi bench --op quantized_matmul --m-range 1:256 --out results/qmm.json
uv run mbi run --backend mlx-lm \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --batch-sizes 1,2,4,8,16,32,64 \
  --slots 0,mid,last \
  --max-tokens 64 \
  --out runs/qwen.jsonl
uv run mbi report runs/qwen.jsonl --report runs/qwen.md --json runs/qwen.json --plots runs/qwen
VLLM_BATCH_INVARIANT=1 uv run mbi run --backend mlx-lm \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --batch-sizes 1,32 --slots 0 --max-tokens 64 \
  --out runs/qwen-invariant.jsonl
uv run mbi bisect --backend mlx-lm \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --prompt-index 0 --batch-size 32 --out runs/bisect.json
```

For a vllm-metal engine check, run these commands from the repo root in a Python environment with the Metal plugin installed.

```bash
python -m mbi run --backend vllm-metal \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --batch-sizes 1,32 --slots 0 --max-tokens 64 \
  --out runs/vllm.jsonl
python -m mbi report runs/vllm.jsonl --report runs/vllm.md
```

[Rebuild the published tables](results/INDEX.md) on CPU with `make reproduce`. Development setup is in `CONTRIBUTING.md`. The measurement contract is `docs/SPEC.md`.

To measure the noise floor, pass `--repeat-control 3` to `mbi run`. This makes three additional calls with each original batch. `mbi report` shows how many complete batches matched, alongside confidence intervals for sequence agreement across prompts. Older runs have no measured repeat control.

### Check arrivals during generation

The [staggered-request experiment](examples/staggered.py) uses an offline
0.34.0 Metal worker and a local Qwen2.5-0.5B-Instruct 4-bit checkpoint.
On an Apple M2 Max, [all 200 probes](results/staggered-m2-max.md) matched
their solo token sequences across staggered arrivals. The experiment
uses synthetic input IDs and compares within each scheduler budget.
Set `MODEL` to the snapshot directory.

```bash
python -m examples.staggered --model "$MODEL" --out runs/staggered.jsonl
```

Each of 200 seeds chooses a probe and two neighbors. The first shares the
initial prefill. The second joins during decoding, prefills in chunks and
finishes before the probe. Each comparison uses the same worker and token
budget for solo and mixed execution. The budgets cycle through 16, 32 and
48 tokens per step. Prefix caching and asynchronous scheduling are off.

The command checks actual worker steps and compares all 12 generated probe
tokens. It exits with an error for incomplete coverage or unequal tokens.
The JSONL records input IDs, arrivals, observed chunks, decode groups, both
outputs and the runtime. To replay a failing seed with the same checkpoint
and software, use a new output file.

```bash
python -m examples.staggered --model "$MODEL" --seed "$SEED" --scenarios 1 \
  --out runs/staggered-replay.jsonl
```

A single-seed replay starts a new worker. If it passes after a failure
in a longer run, repeat the original seed range to reproduce earlier
cache allocations. Each record includes the worker's first seed and a
configuration digest. Use the same weight revision for both runs.

## Configurable sweeps

```sh
uv run python -m mbi sweep configs/quick.toml --out runs/quick
uv run python -m mbi sweep-report runs/quick
```

The quick config runs the fake backend. The full config uses separate bf16, 8-bit and 4-bit Qwen checkpoints with vllm-metal. Edit the model table to select checkpoint IDs or local snapshot paths. Use a pinned snapshot for each checkpoint when comparing results over time.

Each JSONL contains the target batch and its batch-one reference. Slots that resolve to the same row share a cell. The report counts a batch-one reference as identical to itself. Real checkpoints use their tokenizer, including special tokens, to measure prompt length. The fake backend counts whitespace-delimited words. The generated prompt files are in the output directory under `prompts/`.

Run the same command after an interruption to reuse complete cells with matching input and runtime manifests. The sweep publishes `index.json` once all cells are ready. The report writes `sweep-report.md` and `sweep-report.json` with the sequence agreement rate and largest absolute chosen-token logprob difference for each cell.

## Methodology

The harness compares a prompt to itself. Batch size 1 is the reference. Larger batches place that prompt at a chosen slot and fill the other slots from the same prompt set. Decoding is greedy. The first token index that differs is the divergence point. Logprob gaps are reported even when the argmax still agrees, because that is the failure mode that shows up one token later.

The operator bench uses fixed operands and compares a probe row's output bits at different batch sizes. See the [measurement specification](docs/SPEC.md) for the operators exercised by the quick run.

Use [`mbi ablate`](docs/reference/invariant-mode.md#compare-projection-replacements) to measure which dense or quantized projection replacements preserve greedy tokens across batch sizes. The report also shows whether a replacement changed the answer at batch size one.

Layer bisect compares the last real token of the same prompt alone and in a batch. Add `--granularity op` on a [supported MLX-LM checkpoint](docs/SPEC.md#layer-bisect) to find the first norm, attention or MLP tap with different bits. The JSON table and its sibling PNG show how the difference changes through the model.

## What is verified where

| Claim | Where it is checked |
| --- | --- |
| Prompt checksum, metrics, reports, fake divergence, bisect bookkeeping | Ubuntu CI, `pytest` |
| Greedy sampling on tested logits, real MLX-LM fixtures, and stock operator measurements | Hosted macOS Metal job, `pytest -m metal` and `mbi bench --quick` |
| A full mlx-lm or vllm-metal generation is batch-invariant on a given model | Not in CI. Run the commands above on a Mac. The vllm-metal engine path has not been executed in this repository's CI. |

The Metal job publishes its test results and benchmark JSON. Use the device and package versions from the run when interpreting them.

## Threats to validity

- **Padding.** Bisect right-pads each prompt and reads its last real token. For generation, mlx-lm tokenizes each prompt separately and pads the batch internally. The harness rejects batches whose prompts need different numbers of prefill steps, so every row reaches the first decode together. Use equal-length prompts to isolate batch size from padding.
- **Scheduler.** The CLI sizes one engine for the largest requested batch, with a default capacity of at least 64 sequences. Use `--max-num-seqs` to set an explicit limit. A batch above that limit fails. Each batch goes into one `LLM.generate` call. The scheduler can still split rows across GPU steps. The manifest records the resolved sequence and token limits, chunked prefill, and prefix caching.
- **Chip and MLX version.** A dispatch threshold can move between MLX releases and between GPU families. The manifest records both. A bitwise result on an M1 runner is evidence for that chip and that MLX build.
- **Top-k KL is partial.** It is computed on the ids the backend returned, renormalized. It is not the full-vocabulary KL.
- **The 50% slowdown budget** is an end-to-end target. Measure the paired latency and inspect the operations recorded in the manifest before reporting the cost of a replacement. [Performance measurements](#measure-the-cost-of-invariant-sampling)

## Roadmap

The [project roadmap](https://github.com/LxYuan0420/metal-batch-invariance/issues/296) tracks operator measurements, invariant kernel work and engine integration. The [invariant-mode reference](docs/reference/invariant-mode.md) explains how to see which operations were active in a run.

## Support

See [project support and supported versions](SUPPORT.md) for questions and bug reports.
Use the [security policy](SECURITY.md) to report a vulnerability privately.

The [maintainer list](MAINTAINERS.md) and [CODEOWNERS](.github/CODEOWNERS)
identify who reviews changes. See [governance](GOVERNANCE.md) for project
decisions and the [code of conduct](CODE_OF_CONDUCT.md) for community standards
and private reporting.

## License

MIT. Copyright 2026 Lik Xun Yuan.
