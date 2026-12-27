# Measurement spec

This document defines the harness, the success criteria, and what is out of scope.
Kernel behavior and the upstreaming proposal live in `docs/RFC.md`.

## Prompt set

- 100 prompts, generated from a fixed LCG seed and committed as `data/prompts.jsonl`.
- A SHA-256 of that file is stored in `data/prompts.sha256` and checked by the test suite.
- Prompts mix short factual lines, arithmetic, instructions, a shared prefix with distinct endings, and longer passages, so both prefill shape and decode length can move the numerics.
- Regeneration must reproduce the committed file byte for byte.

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

One `generate` call is one batch. The record kept for the target row stores that call's latency. The vLLM engine starts before the first timed call. Throughput is generated tokens in the call divided by latency.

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
- the first divergent token index, or the shorter length if one sequence is a prefix of the other
- the max and mean absolute difference of chosen-token logprobs over the common prefix
- partial KL, when both sides have a top-k distribution for that token: the two distributions are unioned, missing ids are filled with a floor of `-1e9`, both are renormalized, and KL is computed reference to candidate
- latency and tokens per second

The summary is the percent of identical sequences, the distribution of first-divergence indexes, the worst logprob gap, the mean partial KL, and the slowdown against the reference.

Plots, when matplotlib is installed: a histogram of first-divergence indexes, identical-sequence rate by batch size, and latency by batch size. Reports are Markdown and JSON.

## Operator microbenchmarks

`mbi bench` runs on Apple Silicon. Each operator is compared, row by row, with the same row executed at batch size 1.

| Operator | What varies | Invariant implementation |
| --- | --- | --- |
| Quantized matmul | M = 1..64 | Fixed tile (default 16) so every row is evaluated at the same M, plus a dequantize-and-locked-matmul path |
| Dense matmul | shapes that select gemv, wide gemv, or split-K in MLX | A Metal kernel with one sequential K reduction and no split-K. A fixed-tile `mx.matmul` path is available for speed and is reported separately |
| Paged-attention decode | batch and sequence length, including lengths above and below 512 | Online softmax over KV chunks of a fixed 512, independent of batch size |
| RMSNorm and softmax | row count | One row, one reduction, no split across rows |

"Bitwise equal" means the float bits of each real row match the batch-1 reference after `mx.eval`. The default MLX operator is timed on the same shapes so the report shows whether the stock kernel already matches, and what the invariant path costs.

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

## Layer bisect

`mbi bisect` runs the prompt alone and inside a batch, captures the last real token's hidden state after each transformer block, and reports the first block whose max absolute difference exceeds the tolerance. The fake backend implements the hook in-process. The mlx-lm backend wraps `layers[i].__call__` on a loaded model. vLLM's engine does not expose per-layer hidden states through `LLM.generate`; that path is not hooked.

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
