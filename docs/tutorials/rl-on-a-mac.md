---
quadrant: tutorial
---

# Check sampling probabilities during training

A sampler draws an answer. Before updating the weights, the trainer
scores that same answer again. If the two computations agree, the
trainer probability divided by the sampler probability is exactly 1.
This example measures that ratio inside the training loss.

## Run 200 steps

From the repository root on Apple Silicon, run

```sh
uv run --frozen --extra metal python -m examples.rl.run
```

The example builds a small Qwen2 locally. No checkpoint download is needed.
Open `runs/rl/training.svg` to see the reward and the largest absolute ratio
error at each step. The command also writes `steps.csv` and
`training.json.gz` with the actions, chosen log probabilities and run settings.
Use `--out runs/another-trial` to keep an earlier run.

## Read the result

On an M2 Max with MLX 0.32.5 and MLX-LM 0.32.2, the command printed

```text
Mean reward (first and last 40 steps)  55.00% / 97.81%
stock   8/1600 exact logprobs, max |ratio - 1| 0.0068341505
matched 1600/1600 exact logprobs, max |ratio - 1| 0
```

![Reward rises over 200 steps. Stock scoring drifts while matched scoring stays at zero ratio error.](rl-on-a-mac.svg)

The first eight scores match in both paths because the policy starts
with equal probability for both answers. Over the run, the largest stock
error was about 0.68%. The matched path uses the sampler's projection
shapes and attention grouping in a [single teacher forward](../how-to/check-token-scores.md).
If a matched score differs even by one bit, the command saves the files
and exits with an error.

## What learns

Each step asks whether one digit from 2 through 9 is odd. MLX-LM draws
eight independent one-token replies, one request at a time. A correct
reply earns 1 and an incorrect reply earns 0. Each group of eight steps
visits all digits in shuffled order.

The two-layer 4-bit Qwen2 stays frozen. A trainable FP32 linear layer maps
its 128 centered log probabilities to two possible answers, `0` and `1`.
The sampler records the chosen score after masking the other tokens.

Both trainer paths use the same weights and sampled actions. Only the
matched path updates the linear layer. The update weights each probability
ratio by the answer's reward relative to its group, centered and divided
by the group standard deviation. Equal rewards give zero update.

This is a one-step contextual bandit with group-relative rewards. The
curve measures training on eight repeated inputs. It cannot show whether
the policy generalizes or whether matching scores improves learning.

To inspect the saved run on a CPU, run `make check-results` from the
repository root. It verifies the [recorded log](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/rl-training-m2-max.json.gz)
and rebuilds the chart in memory. To change the seed, learning rate or
group size, copy [config.toml](https://github.com/LxYuan0420/metal-batch-invariance/blob/main/examples/rl/config.toml)
and pass `--config PATH`.
