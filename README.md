# metal-batch-invariance

Measure, locate, and remove batch-size nondeterminism in vllm-metal (vLLM on Apple Silicon through MLX).

The same prompt, decoded greedily, can emit different tokens at batch size 1 and batch size 32. This repository is the harness, the operator microbenchmarks, and a flag-gated set of batch-invariant MLX kernels for that bug.

See the [API stability policy](docs/reference/api-stability.md) for supported commands, Python imports and the run-file compatibility rules.

## The problem

Greedy decoding is a function of the logits. On Metal, several kernels choose their implementation from the shape of the batch. A different kernel is a different floating-point reduction order. The values move by a few ulps. When two candidate tokens are close, the argmax flips, and every later token diverges.

A control reported on [vllm-project/vllm-metal#1233](https://github.com/vllm-project/vllm-metal/issues/1233) is the concrete observation: a greedy request run alone and the same request inside a mixed batch diverged at token 46, with the note that the logits are not batch-invariant. The sampling change in that issue is not the cause. The greedy control still moved.

## Why it matters

- Reinforcement learning that computes logprobs in one process and samples in another assumes the two agree. A batch-dependent logit breaks importance weights.
- An evaluation that sometimes runs at batch 1 and sometimes at batch 32 is not a single number.
- A bug that appears only inside a large batch is miserable to bisect if the tokens have already wandered off.

## Prior art

- Upstream vLLM tracks batch invariance in [vllm-project/vllm#27433](https://github.com/vllm-project/vllm/issues/27433) and ships it behind `VLLM_BATCH_INVARIANT=1`. The design disables kernels whose numerics depend on batch shape. It covers NVIDIA, AMD, and XPU, not Metal. See the [batch invariance docs](https://docs.vllm.ai/en/stable/features/batch_invariance/).
- Thinking Machines, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), is the write-up that work follows: most of the nondeterminism is reduction order inside kernels selected by shape, not random seeds.
- [ml-explore/mlx#4819](https://github.com/ml-explore/mlx/issues/4819) shows quantized matmul flipping tokens because the Metal dispatch picks `qmv`, `qmv_wide`, or a split-K kernel from the row count M. A fixed tile size makes a row match the same row run alone.

## Suspected sources on Metal

These are the operators the microbenchmarks isolate. They are hypotheses with public evidence, not a claim that every model hits every one.

1. **Paged-attention decode split.** vllm-metal's decode path chooses a split-KV launch from occupancy. Occupancy depends on how many decode rows are in the step and on the sequence length, so the same row can be split differently at batch 1 and batch 32. The invariant kernel always walks the KV in chunks of 512 and merges the online softmax in that fixed order.
2. **Quantized matmul.** MLX's `QuantizedMatmul` dispatch in `mlx/backend/metal/quantized.cpp` selects the kernel from M (`use_qmv_wide` once M is at least 2, then `get_qmv_batch_limit` and split-K). The invariant path evaluates every row inside a tile of fixed M (default 16), including a batch of one, which is zero-padded up to that tile.
3. **Dense matmul.** MLX picks gemv, `gemv_wide`, or a split-K GEMM from the shape (`mlx/backend/metal/matmul.cpp`). The strict kernel computes each output with one sequential reduction over K and never splits K. A faster tiled `mx.matmul` path keeps MLX's own kernel but forces every tile to the same M; it is reported separately because that kernel may still split K internally.
4. **RMSNorm and softmax**, when a reduction is split across rows. The invariant versions reduce one row at a time.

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
reporting path with zero installed operations. vLLM-Metal supports only stock
measurements until its engine can apply invariant operations.

On a Mac, after `uv sync --group dev --extra metal`:

```bash
uv run mbi bench --out results/ops.json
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

`results/README.md` is the sheet for numbers from that machine. Development setup is in `CONTRIBUTING.md`. The measurement contract is `docs/SPEC.md`.

To measure the noise floor, pass `--repeat-control 3` to `mbi run`. This makes three additional calls with each original batch. `mbi report` shows how many complete batches matched, alongside confidence intervals for sequence agreement across prompts. Older runs have no measured repeat control.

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

The operator bench does not go through a model. It builds one matrix or one KV cache, runs the stock MLX op and the invariant op at several row counts, and compares each row's bits to the row run alone.

Layer bisect hooks mlx-lm transformer blocks and compares the last non-padding token. It finds the first block that moved. It does not by itself name the GEMM inside that block; the operator bench is what isolates the GEMM.

## What is verified where

| Claim | Where it is checked |
| --- | --- |
| Prompt checksum, metrics, reports, fake divergence, bisect bookkeeping | Ubuntu CI, `pytest` |
| Invariant kernels match batch size 1 in the float bits, and the bench runs | macOS GitHub runners, `pytest -m metal` and `mbi bench --quick` |
| A full mlx-lm or vllm-metal generation is batch-invariant on a given model | Not in CI. Run the commands above on a Mac. The vllm-metal engine path has not been executed in this repository's CI. |

Kernel numerics are only as true as the macOS job that compiled them. If that job did not run, the README's release notes say so. Do not treat a skipped metal test as a pass.

## Threats to validity

- **Padding.** Bisect right-pads each prompt and reads its last real token. For generation, mlx-lm tokenizes each prompt separately and pads the batch internally. The harness rejects batches whose prompts need different numbers of prefill steps, so every row reaches the first decode together. Use equal-length prompts to isolate batch size from padding.
- **Scheduler.** The CLI sizes one engine for the largest requested batch, with a default capacity of at least 64 sequences. Use `--max-num-seqs` to set an explicit limit. A batch above that limit fails. Each batch goes into one `LLM.generate` call. The scheduler can still split rows across GPU steps. The manifest records the resolved sequence and token limits, chunked prefill, and prefix caching.
- **Chip and MLX version.** A dispatch threshold can move between MLX releases and between GPU families. The manifest records both. A bitwise result on an M1 runner is evidence for that chip and that MLX build.
- **Top-k KL is partial.** It is computed on the ids the backend returned, renormalized. It is not the full-vocabulary KL.
- **Locked matmul is a different algorithm from `mx.matmul`.** It is batch-invariant with itself. It is not claimed to match MLX's default bits.
- **The 50% slowdown budget** is an end-to-end target for a model run. The locked dense kernel is a sequential reduction and can miss that budget. The bench prints the cost. `MBI_DENSE_IMPL=tiled` keeps a fixed MLX tile when the strict kernel is too slow; read the RFC before treating tiled mode as split-K-free.

## Roadmap

The flag and the kernels in this repository are the patch we want vllm-metal to absorb. The upstream note covers the design, the rollout behind `VLLM_BATCH_INVARIANT`, and the MLX changes worth asking for (an opt-in quantized matmul that does not switch on M, and a dense matmul that does not split K). Landing those in `ml-explore/mlx` is what makes the mode fast enough to default on for reproducibility work.

## Support

See [project support and supported versions](SUPPORT.md) for questions and bug reports.
Use the [security policy](SECURITY.md) to report a vulnerability privately.

## License

MIT. Copyright 2026 Lik Xun Yuan.
