---
quadrant: how-to
---

# Compare sampler and trainer scores

In reinforcement learning, a sampler generates replies and a trainer
scores them again. If both use the same weights and scoring rules before
an update, each probability ratio should be close to one. A difference
changes how much weight that token gets during training.

## Try the recorded example

Run this from the checkout with Python 3.11 or newer. No packages or model
weights are required.

```sh
python3 -m mbi rl-check tests/fixtures/rl-sampler.jsonl tests/fixtures/rl-trainer.jsonl
```

```text
Exact chosen logprobs: 24/32
Max |ratio - 1|: 0.0157477086
Mean |ratio - 1|: 0.00364985293
Sampled KL proxy (nats/token): 2.75950144e-05
```

The fixtures contain the first four bundled prompts' eight greedy tokens
from Qwen2.5-0.5B-Instruct-4bit (`a5339a4`) on an M2 Max. The sampler
decoded incrementally. The trainer side used one full forward pass over
the same sequences, with no weight update. On the first token, 2014,
the logprob went from `-0.359375` to `-0.34375`. The trainer assigned
`exp(0.015625)` times the original probability, about 1.57% more.

## Check your own scores

Save one JSON object per reply in each file. Use a unique `prompt_id`
for each sampled reply. Logprobs use natural logs. For example, the first
two tokens of the recorded sampler row are

```json
{"prompt_id":"p000","token_ids":[2014,11625],"chosen_logprobs":[-0.359375,-0.546875]}
```

Feed those exact tokens back through the trainer with the same prompt,
tokenizer and preceding tokens. Keep only the scores of the emitted
tokens, excluding padding and prompt tokens.

```json
{"prompt_id":"p000","token_ids":[2014,11625],"chosen_logprobs":[-0.34375,-0.546875]}
```

```sh
mbi rl-check sampler.jsonl trainer.jsonl
```

Add `--plot ratios.png` for a histogram if Matplotlib is installed.
Positive values mean the trainer gave the token more probability.

You can also pass [saved runs](../reference/run-schema.md) with complete
token IDs and chosen logprobs. The command matches `prompt_id`,
`batch_size` and `slot` regardless of file order. On compact rows, supply
both batch fields or omit both for batch size 1 and slot 0. Two saved runs
must have the same prompt checksum.
Missing or duplicate rows and changed token sequences stop the comparison.
Use [`mbi compare`](read-a-report.md) to investigate different generations.

## Interpret the numbers

Every emitted token counts equally. Exact matches compare the stored
scores as binary64 values, including the sign of zero. For each token,
`d = trainer_logprob - sampler_logprob` and `ratio = exp(d)`.
The KL proxy averages `ratio - 1 - d`. Its expectation equals KL from
sampler to trainer when tokens are drawn from the sampler distribution
and both policies share support.

Greedy tokens select only the winners. Treat their proxy as a diagnostic.
For example, the [full-vocabulary comparison](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/rl-parity-m2-max.md)
measured 2.11e-5 nats per token on this case. Scores for the chosen tokens
alone cannot recover that value.

To see what fixed the score differences in a separate single-request
experiment, see [Matching the solo sampler](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/rl-parity-m2-max.md#matching-the-solo-sampler).

## Check scores after a weight update

Run this from a checkout on Apple Silicon. The test builds a two-layer
Qwen2 locally and keeps the same sampler alive for ten optimizer steps.

```sh
uv run --frozen --extra metal pytest -m metal tests/test_teacher_forward.py -k refit
```

1. Keep the optimizer weights in FP32. Cast a copy to FP16 and use MLX
   affine quantization with four bits per weight and groups of 64.
2. Dequantize that snapshot to compute next-token gradients at the values
   the sampler saw. Apply those gradients to the FP32 weights with SGD.
   This straight-through update retains changes smaller than one quantization step.
3. Pack the updated weights once. Give the sampler the teacher's entire
   parameter tree, including scales, biases and the tied embedding.
   Start a new KV cache because the weights changed.
4. Decode eight tokens. Score the same sequence with the packed teacher
   in one forward pass. Compare every FP16 logprob bit across the 128-token
   vocabulary, including tokens the sampler did not choose.

Each update must change the packed embedding and the first score vector on
the same prompt. This catches a stale sampler even if its answer looks right.
The equality check covers the two quantized scoring paths. It makes no
claim about the FP32 training loss or gradient reproducibility.

## Check the backward pass

Run the same eight training examples five times per microbatch width.
The test prints the number of FP32 gradient entries with different bits.

```sh
uv run --frozen --extra metal pytest -sm metal tests/test_backward_determinism.py
```

On an M2 Max with MLX 0.32.5 and MLX-LM 0.32.2, repeating the full batch
changed up to 615 of 312,448 entries in one run. The differences were in
the tied embedding. The same token can occur in several rows, so its
embedding gradient receives several floating-point additions.

The opt-in [ordered embedding](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/examples/ordered_embedding.py)
keeps the native forward lookup and tied readout. Its backward pass sorts
token IDs stably, then uses `mx.segmented_mm` to sum each token's contributions
in a fixed order. The extra sort and one reduction per vocabulary entry
can be costly on large tables.

| Microbatch width | Maximum changed entries on repeat, stock | Ordered | Ordered vs one full batch |
| ---: | ---: | ---: | ---: |
| 8 | 615 | 0 | 0 |
| 4 | 155 | 0 | 161,766 |
| 2 | 0 | 0 | 295,111 |
| 1 | 0 | 0 | 295,415 |

The first two counts compare each repeat to the first pass at the same
width. Stock counts can vary. The final column compares the first pass
at each width to the ordered width-eight run. Splitting a batch changes
the shapes and the order of gradient accumulation. Keep the microbatch
width fixed when reproducing an update.
