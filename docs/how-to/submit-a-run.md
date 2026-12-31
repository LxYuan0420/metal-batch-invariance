---
quadrant: how-to
---

# Submit a batch-32 run

The [leaderboard](../leaderboard/index.md) compares the 100 prompts in
`data/prompts.jsonl`. It accepts native token IDs from MLX-LM or
vLLM-Metal. An HTTP client cannot verify the server's batch placement.

## Record the workload

Start from the repository root with your [backend](../reference/backend-support.md)
installed. Use a public model identifier and the correct weight format.
For example, with a cached Qwen checkpoint:

```sh
mbi run --backend mlx-lm --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --quantization 4bit --batch-sizes 1,32 --slots 0 --max-tokens 64 \
  --out runs/worker.jsonl
```

Each target needs 64 emitted token IDs in both calls. Early stops change
the workload and make a run ineligible. Keep the default sampling and
turn off repeat controls. For vLLM-Metal, keep prefix caching off.

## Check the recording before sharing

Review the manifest and every generation locally. They can include paths,
environment values, text and token scores. Only submit recordings cleared
for public distribution. Never include credentials or private prompts.
Do not edit measurements. Keep private recordings out of the submission.

For a reviewed public recording, use a new name under `results/submissions/`.
From the repository root:

```sh
gzip -n -c runs/worker.jsonl > results/submissions/worker.jsonl.gz
python3 -m scripts.leaderboard results/submissions/worker.jsonl.gz > results/submissions/worker.json
python3 -m scripts.leaderboard
make check-docs
```

Open `.cache/doc-site/leaderboard/index.html`. Submit the two files in a PR
and include the checkpoint revision, the command and the machine used.
The existing seed entries reference recordings already in `results/`.

## What the build checks

Format 1 records the relative run path, compressed SHA-256, selected
manifest fields and the observed match count, pair count and total
batch time. Generate the JSON with the command above. CI rebuilds it from
the recording and rejects changed fields, duplicate runs and incomplete
workloads. The archive limits are 8 MiB compressed and 16 MiB expanded.

The site downloads contain only the agreement flag and batch time in
seconds for each target in corpus order. The comparison with stock also
requires matching runtime and engine settings. A missing or ambiguous
stock reference leaves those cells unavailable.

These checks establish consistency with the submitted data. Reviewers
still need to check the reported hardware and checkpoint revision. A
single timing pass cannot establish a speedup.
