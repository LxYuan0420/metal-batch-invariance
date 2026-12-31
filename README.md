# Metal Batch Invariance

Does a prompt give the same answer when other requests join the batch?
`mbi` compares greedy generations, reports the first token that differs
and measures how much token scores change even when the text stays the same.

On an M2 Max, adding seven neighbors changed the output tokens in
[13 of 80 comparisons across five models](results/families-m2-max.md).
All 80 first-token scores changed.

## Try a recorded run

From the repository root, use Python 3.11 or newer. This reads an MLX-LM
recording from a Mac and runs on any CPU without installing dependencies.

```sh
python3 -m mbi report tests/fixtures/mlx-lm-qwen2.5-smoke.jsonl --report runs/sample.md
```

Open `runs/sample.md`. The same prompt produced the same four tokens at all
five larger batch sizes (`identical 5/5`). The largest change in a chosen
token's log probability was `0.015625`. [How to read a report](docs/how-to/read-a-report.md)

## Test a model on Apple Silicon

With [uv](https://docs.astral.sh/uv/) installed, run this command.
The first run downloads a small Qwen checkpoint. You can also pass a local
MLX-LM checkpoint directory to `--model`.

```sh
uv run --frozen --extra metal mbi run --backend mlx-lm \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --batch-sizes 1,8 --slots 0 --limit 2 --max-tokens 16 \
  --out runs/qwen.jsonl --report runs/qwen.md
```

This compares two prompts alone and in the first slot of a batch of eight.
Add [`--ops solo_qmm,unpad`](docs/reference/invariant-mode.md#run-one-configuration) to try preserving solo outputs.
Use `--repeat-control 3` to check whether repeating each unchanged batch also
changes the output. For other backends, see [offline vLLM-Metal](docs/reference/invariant-mode.md#offline-vllm-metal-workers)
or [HTTP completions](docs/reference/backend-support.md#http-completions).

## Investigate a difference

| Goal | Where to start |
| --- | --- |
| Vary prompt length, batch size and slot | [Run a sweep](docs/how-to/run-a-sweep.md) |
| Find the first layer or operation with different values | [Trace a prompt with `mbi bisect`](docs/SPEC.md#layer-bisect) |
| Test which replacements preserve the original answer | [Compare replacements](docs/reference/invariant-mode.md#compare-projection-replacements) |
| Keep the original Qwen3.5 solo answer in a batch | [Compare projection width and attention padding](docs/reference/invariant-mode.md#trace-a-qwen35-mismatch) |
| Measure latency, throughput and memory | [Time paired runs](docs/how-to/measure-performance.md) |
| Check trainer scores on sampled tokens | [Compare saved logprobs](docs/how-to/check-token-scores.md) · [Match the solo sampler on Qwen2.5](results/rl-parity-m2-max.md#matching-the-solo-sampler) |
| Check Qwen sparse attention without model weights | [Run `python -m mbi qsa`](docs/how-to/check-qsa.md) in a vLLM-Metal environment |
| Reproduce Apple Silicon measurements | [Results and commands](results/INDEX.md) · [Staggered arrivals](results/staggered-m2-max.md) · [Qwen sparse attention](results/qsa-m2-max.md) |

Invariant mode is opt-in. Check the [supported models and operations](docs/reference/backend-support.md)
and compare against a stock solo run. A replacement can agree across batch
sizes and still change the original answer.

[Documentation](docs/index.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](https://github.com/LxYuan0420/metal-batch-invariance/issues/296) · [Support](.github/SUPPORT.md) · [Security](.github/SECURITY.md) · [MIT license](LICENSE)
