# Which worker changes keep a greedy answer stable?

**Both fixed paged decode and fixed quantized matrix multiplication
(QMM) were needed** for all 100 short prompts to match their own solo
token sequences at batch 32. The worker exposed those two replacements
on this 4-bit model, so the four runs below cover every subset. There
was no separate dense projection to replace.

| Corpus | Worker | Matching sequences | Matching chosen scores | Matching top-five lists | Solo sequences matching stock |
| --- | --- | ---: | ---: | ---: | ---: |
| Short | Stock | 82/100 | 180/6,400 | 100/6,400 | 100/100 |
| Short | Paged decode | 87/100 | 171/6,400 | 101/6,400 | 87/100 |
| Short | QMM | 83/100 | 175/6,400 | 102/6,400 | 86/100 |
| Short | Both | 100/100 | 6,400/6,400 | 6,400/6,400 | 89/100 |
| 512 tokens | Stock | 32/32 | 35/512 | 32/512 | 32/32 |
| 512 tokens | Paged decode | 32/32 | 33/512 | 32/512 | 32/32 |
| 512 tokens | QMM | 32/32 | 96/512 | 96/512 | 32/32 |
| 512 tokens | Both | 32/32 | 512/512 | 512/512 | 32/32 |

The first three counts compare each worker's solo run with its batch-32
run at slot zero. A sequence matches when all generated IDs match.
The next two counts compare individual output positions, including those
after the first changed token. They require exact equality of the recorded
chosen-token logprob or the entire list of top-five IDs and logprobs.
The last column compares the worker's solo token sequences with stock solo.
Enabling both replacements changed 11 of those 100 short-prompt answers.

## Where token checks miss drift

On the 32 prompts of 512 tokens each, stock was sufficient for matching
token IDs. Yet every stock prompt had at least one changed chosen-token
score. With QMM alone, all 32 targets first differed in score at the
fourth output token. Only the combined worker matched every recorded
score and top-five list on both corpora.

The longer prompts exercise decode past the [512-token boundary](../README.md#native-paged-decode-on-m2-max).
The scheduler had an 8,192-token budget per step and chunked prefill
enabled. Submitting 32 prompts of 512 tokens requires more than one
prefill step. The experiment measures complete requests. It does not
identify the kernel that first changed a score. The corpora and
generation lengths also differ. These results cover one device,
checkpoint, slot and set of neighbors.

## Recorded runs

- [Short prompts](../../data/prompts.jsonl), 8 to 126 input tokens and
  64 generated tokens per target. [Stock](short/stock.jsonl.gz),
  [paged decode](short/paged_decode.jsonl.gz), [QMM](short/qmm.jsonl.gz),
  [both](short/paged_decode-qmm.jsonl.gz).
- [512-token prompts](512.jsonl.gz), 16 generated tokens per target.
  [Stock](transition/stock.jsonl.gz), [paged decode](transition/paged_decode.jsonl.gz),
  [QMM](transition/qmm.jsonl.gz), [both](transition/paged_decode-qmm.jsonl.gz).

Each gzip file for a worker contains a run manifest and one generation
record per target and batch size. The two local checkpoint paths in
the manifest were replaced with the model ID. Generation records,
including timing fields, are unchanged. The runs used fresh engines
in sequence. Use a paired timing study to estimate cost.

Against the earlier [stock measurement](../acceptance/off.jsonl.gz),
all 200 short-prompt records retained their token IDs. Three batch-32
targets (`p024`, `p046`, `p068`) differed in chosen scores and top-five
lists. That explains why the position counts differ between studies.
For the [combined worker](../projection-schedules/tile32.jsonl.gz),
every generation field except latency matched in all 200 records.
Replaying the first two short targets alone and at batch 32 reproduced
all generation fields except latency for each single-operation worker.

## Reproduce

Inspect one run from the repository root on a CPU.

```sh
mkdir -p runs/worker-check
gzip -dc results/worker-ablation/short/paged_decode-qmm.jsonl.gz > runs/worker-check/both.jsonl
python -m mbi report runs/worker-check/both.jsonl --report runs/worker-check/both.md
```

The measurement used an Apple M2 Max with 32 GiB, macOS 27.2.1 arm64,
Python 3.12.7, MLX 0.32.4, MLX-LM `0.32.3.dev12+g4cfc64784`,
vLLM `0.34.0+cpu` (`62d4bc3c7`) and vLLM-Metal 0.34.0 with GPU execution.
The engine reported a BF16 model configuration. The run used greedy
sampling with seed zero and prefix caching off. The QMM worker used 32-row tiles. The fixed decoder
used 512-token partitions. The sampler stayed native.

In the [offline worker environment](../../docs/reference/invariant-mode.md#isolate-worker-replacements),
set `MODEL` to a local snapshot of `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
at revision `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. Each target
occupies slot zero with the next 31 prompts as neighbors, wrapping around
the corpus. Use fresh output directories.

```sh
export HF_HUB_OFFLINE=1 VLLM_METAL_MULTIMODAL_MODE=text-only VLLM_BATCH_INVARIANT=0
mkdir -p runs/worker-check
gzip -dc results/worker-ablation/512.jsonl.gz > runs/worker-check/512.jsonl
python -m mbi ablate --backend vllm-metal --model "$MODEL" --ops all \
  --prompts data/prompts.jsonl --batch-size 32 --slot 0 --max-tokens 64 \
  --out runs/worker-check/short
python -m mbi ablate --backend vllm-metal --model "$MODEL" --ops all \
  --prompts runs/worker-check/512.jsonl --batch-size 32 --slot 0 --max-tokens 16 \
  --out runs/worker-check/transition
```

Read each directory's `ablation.md` for token agreement and maximum
logprob gaps. The manifest's `invariant.swapped_ops` lists the active
worker operations for each run. The driver keeps the environment flag
off and selects the subset explicitly.
