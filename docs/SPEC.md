---
quadrant: reference
---

# Measurement spec

This document defines the harness, the success criteria, and what is out of scope.
The [kernel row contract](reference/invariance-spec.md) defines the operator checks.

## Prompt set

- 100 prompts, generated from a fixed LCG seed and committed as `data/prompts.jsonl`.
- A SHA-256 of that file is stored in `data/prompts.sha256` and checked by the test suite.
- Prompts mix short factual lines, arithmetic, instructions, a shared prefix with distinct endings, and longer passages, so both prefill shape and decode length can move the numerics.
- Regeneration must reproduce the committed file byte for byte.

For a custom set, pass `--prompts questions.jsonl`. Give each row a unique
`prompt_id` and number the rows from zero in file order. Blank lines do
not count. Choose `short`, `arithmetic`, `instruction`, `shared_prefix` or
`long` for the category. Use at least two rows for a batch larger than one.

```jsonl
{"prompt_id":"sum","index":0,"category":"arithmetic","text":"What is 12 + 8 × 2?"}
{"prompt_id":"sky","index":1,"category":"short","text":"Why is the sky blue?"}
```

## Decoding

- Greedy. Temperature 0. No nucleus sampling, no penalties, no seed that would change the argmax.
- The same `max_tokens` for every prompt in a run. The default is 64.
- Request the chosen-token logprob, and up to K additional top logprobs when the backend can return them (vLLM `SamplingParams(logprobs=K)`). mlx-lm's public batch API returns the sampled token's logprob only; partial KL is then omitted for that backend and the report says so.

## Batch and slot

For each prompt under test and each requested batch size N:

- N = 1: the prompt is the only row.
- N > 1: build a batch of N strings. The prompt sits at a fixed slot. The other rows are filler prompts from the same set, chosen by walking forward from the target and skipping the target itself. Filler order is a pure function of the prompt index.
- Default batch sweep: `1, 2, 4, 8, 16, 32, 64`.
- Default slots for N > 1: `0`, `N // 2`, and `N - 1`. Batch size 1 has only slot 0.
- The vLLM adapter requests prefix caching off and checks the resolved setting at startup. Every submitted batch must fit the engine's sequence capacity. The scheduler can still split work across GPU steps.

One `generate` call is one batch. The target record stores the call's latency and the target's output length. The vLLM engine starts before the first timed call. Only `mbi perf` counts generated tokens across the whole batch for throughput.

The mlx-lm backend encodes each prompt separately. It adds special tokens unless the prompt already starts with the tokenizer's BOS token. The locked mlx-lm release right-pads unequal prefill rows, adjusts their KV caches, and passes the last real prompt token from every row into the first decode forward. The adapter rejects batches whose rows need different numbers of prefill steps because mlx-lm would start their decode at different times. After decode starts, EOS removes only the finished row.

MLX-LM runs store chosen-token logprobs, an empty top-k list, and the manifest note `partial_kl=unavailable`. The Markdown report explains the missing partial KL.

## Records

Each run writes one JSONL file. The versioned schema and `mbi replay` contract are documented in `docs/reference/run-schema.md`.

- First line: `record_type = manifest`. Model, quantization string, batch sizes, slots, sampling, prompt checksum, package versions, git SHAs when a direct-URL or editable checkout exposes them, OS, machine, Apple chip brand when `sysctl` can read it, and every environment variable whose name starts with `VLLM_`, `MLX_`, or `MBI_`.
- Following lines: one generation record per `(prompt, batch size, slot)`, with token ids, chosen-token logprobs, optional top-k logprobs, text, and timing.

For vLLM runs, the manifest's `engine` object records the resolved model, dtype, context length, logprob mode, chunked prefill, and prefix caching. It also records the model runner's sequence and token budgets and the scheduler's effective active-sequence and scheduled-token limits. Its `notes` count saved target-token steps with fewer top logprobs than requested. Reports display these notes. An unavailable or non-finite chosen-token logprob invalidates the run. The environment snapshot covers the harness process and redacts the value of `VLLM_API_KEY`.

## Comparison

`mbi report RUN.jsonl` treats batch size 1 as the reference and compares every larger batch, at each slot, to that prompt's batch-1 output.

`mbi compare REF.jsonl CAND.jsonl` matches `(prompt_id, batch_size, slot)` to compare two modes at the same physical shape. For a reference with different coverage, see the [pairing rules](how-to/read-a-report.md).

For each pair the report records:

- whether the token-id sequences are identical
- whether every chosen logprob is numerically equal (`scores_identical` is null unless both runs scored the same nonempty token sequence in full)
- the first divergent token index, or the shorter length if one sequence is a prefix of the other
- the max and mean absolute difference of chosen-token logprobs over aligned positions up to the shorter sequence
- partial KL, when both sides have a top-k distribution for that token: the two distributions are unioned, missing ids are filled with a floor of `-80`, both are renormalized, and KL is computed reference to candidate
- batch latency and target output length

The summary is the percent of identical sequences, the distribution of first-divergence indexes, the worst logprob gap, the mean partial KL, and the slowdown against the reference.

For each side, the target rate divides the sum of target output lengths by the sum of batch latencies over matched pairs. Each pair contributes once, including when several candidates share a reference. Repeat controls are excluded.

Plots, when matplotlib is installed: a histogram of first-divergence indexes, identical-sequence rate by batch size, and latency by batch size. Reports are Markdown and JSON.

## Operator microbenchmarks

`mbi bench` runs on Apple Silicon. Each operator is compared, row by row, with the same row executed at batch size 1.

The quick benchmark exercises stock quantized matmul, stock dense matmul and
MLX attention on K/V gathered from pages. It records bitwise row equality,
median latency and latency variation. The attention case runs the MLX
primitive on the gathered arrays. A native engine paged-decode measurement
needs its own backend and evidence.

For a replacement, compare its output with the row run alone after
`mx.eval` and measure its cost on the same inputs. The [kernel guide](how-to/add-a-kernel.md)
describes the tests and the [support matrix](reference/backend-support.md)
lists the measurements each backend currently exposes.

### Quantized matmul dispatch sweep

On an Apple Silicon Mac, install the Metal and development dependencies, then run:

```bash
uv sync --frozen --extra metal --group dev
uv run mbi bench --op quantized_matmul --m-range 1:256 --out results/qmm.json
```

The command writes a JSON table with the input and weight seeds, plus a PNG.
For a smoke test, add `--quick` and use `--m-range 1:4`. Each case fixes the
weights, probe vector and fillers. At each M, separate calls place the probe
at the first, middle and last slots. Moving it preserves the order of the
other M−1 input vectors. Overlapping slots count once. Equality compares the
stored float bits, including signed zero. The figure shows the fraction of
differing output elements across those slots.

The full sweep crosses 4- and 8-bit weights, groups of 32, 64, and 128,
and fp16 and bf16 activations. It covers (K, N) projections of
(2048, 2048), (4096, 4096), and (4096, 11008). Each JSON series lists the
matching M values and the first divergence in the requested interval.
`predicted_vector_limit` records the value of `get_qmv_batch_limit(K, N)`
for the recorded MLX source revision and GPU architecture. On MLX 0.32.4 it
separates the vector and matrix dispatch families for this sweep. MLX 0.32.5
can select other kernels before it tests the threshold. The report marks an
onset at that threshold only when all smaller M values were tested and matched. A partial range can leave this field null.
Identifying the exact kernel requires a trace. With an unknown source or
architecture the threshold is null and the comparison still runs.

### Dense matmul dispatch sweep

Run `mbi bench --op matmul --out results/dense.json` on Metal. The full grid
crosses M=1 through 256, K in {512, 2048, 4096, 14336}, N in
{512, 2048, 4096, 32000}, and float16 and bfloat16. Use `--quick` for
K=N=512, or `--m-range START:END` to select an inclusive range of M.

Each case fixes a seeded input matrix X and weight matrix W. Each input row
first runs alone through `X[i:i+1] @ W.T`. For each M, the harness then
materializes the entire `X[:M] @ W.T` output before comparing all M rows
as unsigned 16-bit words. Each measurement records whether every bit matched,
how many output words differed, and how many rows had a difference.

The path column predicts a family for contiguous X[M,K] and transposed
W[N,K] from the recorded MLX source and device architecture. On the M2 Max,
M=1 uses GEMV. With several rows, a small output tile grid and a sufficiently
long K can select split-K. Other measured shapes use regular GEMM. Wide GEMV
requires GPU generation 15 or later. An unverified source or ambiguous path
is labeled `unknown`. A predicted family can use more than one reduction
order. A kernel trace is needed to identify the actual dispatch.

Add `--compare-locked` to compare the built-in fixed-order dense projection on
the same inputs. The built-in kernel requests safe Metal math explicitly. This
requires an MLX release with custom-kernel compiler options, such as 0.32.4.
It uses one fp32 accumulator per output, visits K in ascending
order, and casts once to the input dtype. `compare_locked` records `builtin`.
A registered `matmul` replacement takes precedence and records `registered`.
Its support predicate receives (M,N,K), the dtype name and `None` for
quantization. Each supported batch is compared with that implementation's
own single-row result. Unsupported comparisons have null counts. Add `--repeats N`
to time N warmed, alternating stock and locked calls on resident inputs. The
per-shape `timing` object records both median latencies in milliseconds.

### Projection cost per cached decode step

Use a local MLX-LM Llama, Qwen2 or Qwen3 checkpoint. Run on an idle Mac
with the Metal and plotting dependencies installed. Leave
`VLLM_BATCH_INVARIANT` unset so both arms use the same stock sampler.

```sh
uv run --extra metal mbi bench --compare-invariant --model "$MODEL" \
  --batch-sizes 1,2,4,8,16,32 --repeats 7 --out runs/cost.json
```

Each batch takes the first B bundled prompts. Before each timed step,
MLX-LM prepares a fresh stock cache and primes the first token. The timer
covers one call to `GenerationBatch.next()` and synchronization of the
next token's forward pass and sampling. The fixed arm replaces all available
dense and affine projections, including a tied readout. Attention stays
stock. This measures a cached MLX-LM step. It excludes checkpoint loading,
prefill, network latency and vLLM scheduling.

An untimed step records every projection call by layer, shape, dtype, bias
and quantization format. Each group runs all its original inputs and
weights under one synchronization fence per arm. Per-call costs divide
group latency by its call count. Each comparison
warms both arms once, alternates which runs first and synchronizes on both
sides of the timed work. The default is seven pairs. `--quick` uses batches
1 and 2 and three pairs unless overridden.

The prediction starts with the median stock step time. For each shape,
add its call count times the median paired change per call. Divide by B for
the amortized cost per output token. The predicted ratio uses the median
stock step as its denominator. The measured ratio is the median of the
paired fixed/stock ratios. The residual is measured minus predicted ratio. Isolated calls pay synchronization overhead and
can miss overlap in the complete step. Use the measured time to evaluate
speed and a separate token comparison to assess invariance.

The JSON includes paired timings, runtime versions, input lengths and
weighted costs per layer. The sibling Markdown table lists the shapes and
prediction errors. The PNG compares the estimated cost of each operation
and the measured step latency across batch sizes.

### Stock scaled dot-product attention

On a Mac with Metal, run the following command.

```sh
mbi bench --op sdpa --out results/sdpa.json
```

The JSON records native-word mismatch counts for every source row against
its own batch-1 output. The sibling Markdown table groups batch sizes with
equal and different results for each shape. It highlights key lengths 512
and 513. Use `--quick` for a smaller grid.

The full grid uses batch sizes 1, 2, 4, 8, 16 and 32, key lengths 1, 16, 128,
512, 513 and 2048, head dimensions 64 and 128, and 1, 4 or 8 query heads
per key/value head. Each fp16 shape runs as both prefill and single-query
decode. Decode queries the final key position. Both modes use causal and
128-token sliding-window attention. The window includes the current token.

### Native paged-attention decode

Use an Apple Silicon environment with the native `vllm-metal` plugin, this
package and matplotlib installed. From the repository root, run:

```bash
python -m mbi bench --op paged_decode --out runs/paged.json
```

The default quick operator benchmark gathers a paged KV cache and calls MLX
SDPA. The targeted command above calls the engine's native decode primitive.
It uses one query token per request, 14 query heads, two KV heads and a head
dimension of 64, matching the Qwen2.5-0.5B attention geometry. Query and KV
data use fp16. Each request owns shuffled physical pages. Changing batch size
or page size preserves its logical inputs.

The full grid covers B=1, 2, 4, 8, 16, 32 and 64, block sizes 16 and 32, and
lengths 64, 256, 511, 512, 513, 1024, 1025, 2048 and 4096. Add `--quick` for
B=1, 4 and 32 at lengths 511, 512 and 513. Each batch output is compared with an
independent B=1 call for every row. A single changed fp16 word marks that row.
The JSON lists its zero-based index.

The native diagnostic reports the selected kernel family after evaluation.
For these equal-length requests, the partition count is the sequence length
divided by the selected partition width, rounded up. An unsplit launch has
one partition. The JSON records both the batched and solo dispatch. The
sibling PNG shows the fraction of mismatching rows and both partition counts.
The study also records the loaded native extension's SHA-256, the detected GPU
core count and the engine's minimum decode grid. Run with default routing.

### Row-wise operators and the language-model head

Run `uv run mbi bench --op row_ops --out runs/row-ops.json` on Metal for the fixed
RMSNorm, softmax, RoPE, embedding and dense vocabulary-projection grid. The JSON
records the runtime, seeds and mismatch counts at each sampled slot. The sibling
Markdown table reports the first **tested** row count with different output bits.
Use `--quick` for the small two-dtype smoke grid.

Full runs use 1, 2, 3, 4, 8, 16, 31, 32, 33, 64, 128, 1024 and 4096 rows at
hidden widths 896, 2048, 4096 and 8192 in fp16 and bf16. RoPE uses the same
nonzero sequence position for each row. Embedding and the tied language-model
head use a 32,000-entry vocabulary. The selected first, middle and last rows
are each compared with an independent one-row call on that exact input.

## Layer bisect

`mbi bisect` runs the prompt alone and inside a batch, captures the last real token's hidden state after each transformer block, and reports the first block whose max absolute difference exceeds the tolerance. The fake backend implements the hook in-process. The mlx-lm backend wraps `layers[i].__call__` on a loaded model. For native paged prefill, enable the diagnostic and select the engine backend.

```bash
MBI_VLLM_TRACE_LAYERS=1 mbi bisect --backend vllm-metal --model "$MODEL" \
  --prompt-index 0 --batch-size 32 --slot 0 --tol 0 --out runs/engine-blocks.json
mbi bisect --backend mlx-lm --model "$MODEL" \
  --prompt-index 0 --batch-size 32 --slot 0 --tol 0 --out runs/mlx-blocks.json
```

Both reports use zero-based block indices. A null `first_layer` means the
largest absolute difference at every measured block was within `--tol`. A
non-finite activation raises an error that identifies the block.
Compare `prompt_token_ids_sha256` before comparing the reported layers. This
fingerprint hashes the ASCII compact JSON array of token IDs, including special
tokens, for the target prompt.

The engine diagnostic starts its own single-worker engine with prefix caching
off. It applies the same [KV, model length and token budget settings](reference/environment.md)
as a generation run. While enqueuing the cohort it holds the separate engine scheduler without
clearing its cache. It arms the selected request ID before scheduling resumes,
waits for that request's final prefill chunk and
selects its last position from the packed hidden states. The engine's internal
request ID must match the ID returned by the offline enqueue API and the
external ID on the completed output. A prefix-cache hit on any request
invalidates the comparison. The capture
checks the number of requests in that forward and the physical slot of the
probe. If the scheduler splits or reorders the cohort, the command reports
the observed count or slot.
The runner hook is removed after each arm. Ordinary generation uses the
unmodified worker.

The MLX-LM block probe uses a right-padded matrix. The engine packs query
tokens into one sequence and routes attention through its paged KV cache.
Matching token IDs establish that both paths saw the same logical probe.
Their reduction schedules and the first observed difference can still differ.

Add `--granularity op` for an MLX-LM operator trace. Full attention in
Llama, Qwen2, Qwen3 and dense Qwen3.5 blocks has ten observation points.
They cover the input norm, query/key/value projections, the input and
output of the attention output projection, the post-attention norm and
the MLP gate/up/down projections. The same taps cover both sliding and
global Gemma 3 text blocks. Its two extra feed-forward norms are omitted.

Qwen3.5 alternates gated delta network (GDN) and full attention blocks.
In a GDN block the four input projections replace the three query/key/value
projections in the trace. The probe also captures the input and output of
the final linear attention projection. These observations do not expose
the recurrent state. All taps observe the last real token in the selected
row during causal prefill.

For GLM-4 MoE Lite blocks with low-rank queries the trace covers the
two query projections and their intermediate norm, the compressed KV
projection and norm, and the input and output of the attention readout.
It records the final MLP vector for both dense and routed blocks.

To check whether batching changed the selected experts, set `MODEL` to
a local GLM-4.7 Flash checkpoint and run:

```bash
mbi bisect --backend mlx-lm --model "$MODEL" --granularity op \
  --batch-size 8 --prompt-index 0 --out runs/route.json
```

Each routed `mlp.gate` row lists `solo_ids` and `batch_ids` in the order
used by the model. `first_expert_set_change` ignores reordering. When both
runs chose the same experts, `same_weights_by_expert` compares their weights
by ID. Otherwise it is null. The plot compares weights in output order.

On M2 Max with MLX 0.32.5, MLX-LM 0.32.2 and `mlx-community/GLM-4.7-Flash-4bit`
at `1454cff`, we replayed prompt indices 0, 1, 3, 6, 10 and 13 from the
five-family experiment. Across 276 gates, 11 switched experts and 21 kept
the same experts in a different order. For prompt 0 the first difference
was a query projection in block 0. The first changed expert set came in
block 20, where expert 14 replaced 27. These are final prompt token
observations. They cannot explain a later token choice by themselves.
Tracing a model does not enable invariant execution for it.

The ordered JSON table records the activation dtype, exact byte equality and maximum absolute difference for each tap. `first_bitwise_op` can precede `first_op_above_tol`, for example when only the sign bit of zero changes. The sibling PNG plots the absolute difference along execution depth. The table identifies the earliest observed difference at a tap. Use the operator benchmarks to isolate a kernel. This command requires MLX-LM and matplotlib.

### DeepSeek V2 operator trace

Run from a checkout with the Metal extra and development dependencies for
plotting. On an M2 Max with [DeepSeek Coder V2 Lite](reference/backend-support.md#compare-lm-studio-with-direct-mlx-lm),
`p012` started with token 3474 alone and 185 in a batch of four.

```sh
mbi bisect --backend mlx-lm --model "$MODEL_DIR" --granularity op \
  --prompt-index 12 --batch-size 4 --slot 0 --out runs/deepseek.json
```

The trace observes the direct query projection or both low-rank query
projections and their norm. It also sees the compressed KV projection,
its norm, the expanded KV projection, the attention readout, the expert
selection in routed layers and the final MLP output.

The first input norm matched. The first difference at the last prompt
token was `layers.0.self_attn.q_proj` (maximum absolute gap 0.0078125).
Layer 16 was the first of 26 routed layers where the selected experts
changed. Expert 42 replaced 15. This locates observed differences, but
does not prove which one changed the answer.

The trace uses one right-padded forward. A separate check instrumented
the normal cached generation path, which processes the last prompt token
separately. At that token both paths agreed on the first differing
projection and the first changed expert set. The cached projection gap
was smaller (about 7.63e-6). Each path preserved its solo and
batched first-token decisions before, during and after tracing.

## Success criteria

On the 100-prompt set, greedy, batch 1 against batch 32 (slot 0), with the invariant mode on:

- 100/100 token sequences identical
- end-to-end slowdown under 50% versus the default kernels on the same prompts

The microbenchmarks are the gate for the kernels themselves: bitwise equality across the swept shapes. The end-to-end criteria need a Mac with the model weights; CI covers the kernels and the fake-backend harness, not a full vLLM engine run.

## Out of scope

- Training, RL loss code, and weight updates.
- CUDA or ROCm batch-invariant kernels. Upstream vLLM already tracks those in issue 27433.
- Replacing vllm-metal's scheduler, sampler, or KV manager.
- Bit-exact agreement with MLX's default kernels. Agreement is required across batch sizes of the invariant implementation, not against a different reduction order.
- Claiming a vllm-metal engine result that this repository's CI did not run.
