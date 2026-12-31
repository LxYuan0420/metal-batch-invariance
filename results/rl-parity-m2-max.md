# Do sampled tokens keep their scores in a full forward pass?

On an Apple M2 Max the MLX-LM sampler emitted the same 32 token IDs with
invariant sampling off and on for each checkpoint. Recomputing their
scores from the full sequence exposed differences in both modes.

| Weights | Invariant sampling | Score dtype | Exact scores | Max gap | Mean KL (nats) | Decode (ms) | Forward (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4-bit | off | float16 | 24/32 | 0.015625 | 2.1099e-05 | 55.92 | 16.52 |
| 4-bit | on | float32 | 1/32 | 0.0141676 | 2.1044e-05 | 56.66 | 16.79 |
| 8-bit | off | float16 | 25/32 | 0.03125 | 4.42014e-05 | 59.52 | 16.31 |
| 8-bit | on | float32 | 0/32 | 0.0361247 | 4.41696e-05 | 60.31 | 16.63 |
| BF16 | off | bfloat16 | 21/32 | 0.125 | 0.00168543 | 121.39 | 21.87 |
| BF16 | on | float32 | 0/32 | 0.130828 | 0.00168325 | 121.63 | 22.25 |

[Measured statistics](rl-parity-m2-max.json) · [Checkpoint revisions](baseline-2027-01/checkpoints.json)
· [Rebuild this table](INDEX.md)

The widest gap shrank on the 4-bit model and grew on the other two.
A lower exact count in FP32 can reflect differences that round to the
same FP16 or BF16 score. The two modes report different precisions.
These results give no evidence that switching the sampler alone makes
training and inference scores interchangeable.

## What the comparison measures

- Decode the first four [prompts](../data/prompts.jsonl) greedily in
  one MLX-LM batch. Retain the full logprob vector for each emitted
  token. Exclude stop tokens.
- Feed the same model each prompt followed by its generated IDs except
  the last. Use one causal forward pass without a KV cache. The final
  prompt position predicts the first generated token. Right padding
  follows the last live token and contributes no scores.
- Gather the **emitted** ID from both vectors even if the trainer would
  choose a different token. Compare the original scores after exact
  widening to FP32. Count equal bits and take the maximum absolute gap.
- For KL only, normalize each rounded vector again in FP64. Compute
  KL(sampler || trainer) over the entire vocabulary and average across
  emitted tokens. These are predictive distributions before the greedy
  decision. They describe more than the probability of the selected ID.

With invariant sampling on, the registered `mlx_lm.greedy_sampling`
operation centers raw logits in FP32 and takes the lowest ID at the
maximum. The full pass applies the same centering before normalization.
Both paths share weights and use native projections and attention.
Incremental decode and the full pass still submit different shapes.
A trainer seeking exact parity must match arithmetic, dtype and reduction
order throughout the model. This probe does not identify which layer
first differs. It runs no backward pass or weight update.

## Matching the solo sampler

In a separate test, the stock sampler decoded each of the 100 bundled
prompts alone. It emitted 64 tokens per prompt. Four uncached forward
passes scored the same sequences for each Qwen2.5-0.5B-Instruct
checkpoint ([4-bit and 8-bit revisions](baseline-2027-01/checkpoints.json)).
Only the teacher computation changed within each comparison.

| Weights | Teacher forward | Exact chosen scores | Exact vectors | Max absolute gap | First mismatch (prompt / step) |
| --- | --- | ---: | ---: | ---: | --- |
| 4-bit | Stock | 5435/6400 | 0/6400 | 0.0625 | p000 / 1 |
| 4-bit | Projection | 5521/6400 | 0/6400 | 0.046875 | p000 / 22 |
| 4-bit | Attention | 5466/6400 | 0/6400 | 0.0546875 | p000 / 0 |
| 4-bit | Combined | 6400/6400 | 6400/6400 | 0 | — |
| 8-bit | Stock | 5538/6400 | 0/6400 | 0.0390625 | p000 / 4 |
| 8-bit | Projection | 5619/6400 | 0/6400 | 0.0390625 | p000 / 1 |
| 8-bit | Attention | 5549/6400 | 0/6400 | 0.046875 | p000 / 41 |
| 8-bit | Combined | 6400/6400 | 6400/6400 | 0 | — |

At step 1 of `p000` on the 4-bit model (counting from zero), the sampler gave the chosen
token a logprob of -0.53125. The stock teacher gave it -0.546875.
An exact vector requires all 151,936 logprobs at that step to match
bit for bit. The three controls each had thousands of exact chosen
scores but no exact vectors.

MLX-LM reserves the last prompt token for the first decode step.
**Projection** processes the preceding prompt tokens together, then
uses a separate one-row matrix for each decode position, including the
tied vocabulary readout. **Attention** keeps prefill together, then groups
the remaining positions as independent single-token queries. They share
keys and values, with a causal mask that hides future tokens.
**Combined** applies both changes within a single model call. The teacher
sees the entire sequence and builds no KV cache.

Two runs on the M2 Max produced byte-identical [4-bit recordings](rl-forward-m2-max-4bit.json.gz).
Both that archive and the [8-bit recording](rl-forward-m2-max-8bit.json.gz)
store emitted IDs, chosen scores and measured counts of exact
vectors. `make check-results` recounts chosen-score matches and checks
the totals. Rechecking every vocabulary entry requires a model run.
The prompts contained 8 to 126 tokens. The longest forward had 189
positions. Longer contexts can select different attention kernels even
when future tokens are masked. These measurements cover one request at
a time on an M2 Max, with no backward pass or weight update.

The extra work is substantial. On the first 4-bit prompt, median time
for a synchronized full forward and normalization rose from 18.5 ms to
76.9 ms over 12 warm pairs in alternating order. This timing is a
single-prompt spot check and excludes sampling.

```sh
uv run --frozen --extra metal python -m examples.teacher_forward \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --out runs/forward-4bit.json.gz
uv run --frozen --extra metal python -m examples.teacher_forward \
  --model mlx-community/Qwen2.5-0.5B-Instruct-8bit --out runs/forward-8bit.json.gz
```

## Run the four-prompt comparison on Apple Silicon

Use a checkout with the Metal extra installed. Set `MODEL` to a local
MLX-LM checkpoint with `args.vocab_size`. The measured models are the
4-bit, 8-bit and BF16 revisions of Qwen2.5-0.5B-Instruct in the baseline.

```sh
python -m examples.rl_parity --model "$MODEL" --out runs/parity.json
```

The [example](../examples/rl_parity.py) measures both settings in one
process. Use `--batch-size`, `--max-tokens` and `--repeats` to change the
workload. A full vocabulary tensor can be large. The example limits one
FP32 logits tensor to 256 MiB. Model weights, caches and intermediate
buffers require more memory.

The table uses one warmup per mode, then six repeats with alternating
order. IDs and parity metrics were identical across the measured repeats
within each mode. Times are medians of synchronized calls. Decode includes
prefill, incremental generation and collecting full vocabulary scores.
Forward includes input assembly, the full pass and normalization.
Both exclude loading weights, tokenization, transfer to NumPy and KL.
These timings describe the probe. They do not predict serving throughput.

Measured on macOS 27.2.1 arm64 with Python 3.12.7, MLX and MLX-Metal 0.32.5,
MLX-LM 0.32.2 and NumPy 2.5.5. The sampler is MLX-LM's batch generator.
The [vLLM-Metal worker study](worker-ablation/README.md) uses a separate
engine and generation path.
