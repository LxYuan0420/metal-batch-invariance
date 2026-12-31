---
quadrant: how-to
---

# Run Metal checks on a self-hosted Mac

Use a self-hosted Apple Silicon runner available to your repository. In GitHub Actions, open **Runners** and check which labels the runner advertises. A job must match every label in its `runs-on` list. A runner with the default labels for Apple Silicon can match this selector.

```yaml
runs-on: [self-hosted, macOS, ARM64]
```

In a maintainer-triggered job, check out the reviewed revision and install `uv`. Run these commands from that checkout with a Metal device available to the runner process.

```bash
uv sync --frozen --extra metal --group dev
MBI_REQUIRE_METAL=1 uv run pytest -m metal --junitxml=runs/metal-tests.xml
uv run mbi bench --quick --out runs/metal-bench.json
```

Keep the JUnit file and benchmark JSON with the job. A successful device probe and completed Metal tests establish what that runner executed. The repository's regular Metal CI uses GitHub-hosted hardware. [GitHub runner labels](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/use-in-a-workflow)

## Repeat the nightly generation check

The nightly workflow runs the first ten public prompts alone and at slot
zero of eight. It repeats each full batch once. The hosted Mac checks
the MLX-LM greedy sampler on 4-bit Qwen2.5-0.5B-Instruct, revision
`a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. Set `MODEL` to the local
checkpoint directory and use the Metal environment.

```sh
VLLM_BATCH_INVARIANT=1 python -m mbi run --backend mlx-lm --model "$MODEL" \
  --quantization 4bit --batch-sizes 1,8 --slots 0 --limit 10 --max-tokens 8 \
  --repeat-control 1 --out runs/canary.jsonl
python -m mbi report runs/canary.jsonl --report runs/canary.md \
  --require-identical --require-repeatable batch
```

For an [offline vLLM-Metal worker](../reference/invariant-mode.md#offline-vllm-metal-workers),
use the engine environment, change the backend to `vllm-metal` and check
the operations in the report. Hosted MLX-LM runs exercise only
`mlx_lm.greedy_sampling`.

Exit 3 means a token sequence changed across batch sizes or a whole
batch failed to repeat. The report also shows chosen-score differences
between batch sizes. Those differences alone do not fail this check.
To exercise the failure path without a model, replace `--backend mlx-lm
--model "$MODEL" --quantization 4bit` with `--backend fake --diverge-at 5`.
The repeated batches agree but the answers change at token index five.

Only scheduled runs open a tracking issue for a failed comparison.
The job keeps the Markdown report for 14 days. Check the workflow logs
for setup, download or generation errors.
