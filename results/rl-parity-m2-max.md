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

## Run on Apple Silicon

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
