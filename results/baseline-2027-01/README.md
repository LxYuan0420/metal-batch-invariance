# Apple M2 Max batch-invariance baseline

Stock greedy decoding matched its solo token sequence in **9,079 of 9,180**
comparisons. Only **215** also matched the chosen token's logprob at every
step. The fixed-batch control matched in **20 of 20** repeats.

The sweep completed all 972 cells across three models, three weight formats
and six input lengths. [Rebuild the tables on CPU](#rebuild-the-reports-on-cpu)
or [run the measurement on Apple Silicon](#reproduce-the-measurement).

[Comparisons by input length](summary.md) · [Machine-readable summary](summary.json)
· [Per-cell confidence intervals](sweep-report.md)

![Token agreement by checkpoint, batch size and input length](agreement.png)

## What the sweep compares

For each target prompt, the harness compares the sequence of generated token IDs
when the prompt runs alone and when it occupies a specified slot in a mixed
batch. Batch size is the number of requests submitted together to `LLM.generate`.
The study did not measure per-step GPU occupancy.

The measurement recipe reads the axes from the full sweep configuration
and supplies nine pinned checkpoint revisions. Each checkpoint uses
six input lengths (128, 511, 512, 513, 1024 and 2048 tokens), ten target prompts
per length, and batch sizes 1, 2, 4, 8, 16, 32 and 64. The target occupies slot
zero, the middle slot or the last slot. These resolve to one distinct slot at B=1,
two at B=2 and three at each larger size. Fillers cycle through the other nine
prompts in the same corpus. Weight formats are BF16, 8-bit and 4-bit for each
of Qwen2.5-0.5B-Instruct, Qwen2.5-3B-Instruct and Qwen3.5-0.8B.
[Sweep axes](../../configs/full.toml) · [Checkpoint revisions and KV budgets](checkpoints.json)

Each larger-batch cell generates its own B=1 reference for each target. A target
can contribute a comparison in several slots. The fixed-batch repeat control
uses Qwen2.5-0.5B-Instruct 4-bit, 128-token inputs, B=32 and slot zero. Each
of its ten batches runs two additional times, giving 20 whole-batch checks.
A repeat must match every row, including its token IDs and recorded logprobs.
The control JSONL stores the match and trial counts for each target batch.
The summary assigns the control a separate runtime ID. The sweep captured
package and environment metadata before generation. The control captured
them afterward, when the vLLM commit and two engine environment settings
were visible. Both recorded the same resolved engine settings.

## Batch 32 against batch 1

Each row compares ten 128-token prompts at slot zero. The first difference
is the zero-based index of the first unequal generated token ID. The gap
is the largest absolute difference between chosen logprobs at aligned output
positions through the end of the shorter sequence. At and after a mismatch,
a gap can compare logprobs of different selected tokens. For Qwen2.5-3B,
the largest gap in each weight format occurred after divergence. Considering
only positions with identical token IDs and identical preceding tokens, the
largest gaps were 0.117824 (4-bit), 0.0867273 (8-bit) and 0.120182 (BF16).
Each checkpoint contributed ten prompts.

| Model | Weights | Identical sequences | First differences | Largest logprob gap |
| --- | --- | ---: | --- | ---: |
| Qwen2.5-0.5B-Instruct | 4bit | 10/10 | none | 0.0585993 |
| Qwen2.5-0.5B-Instruct | 8bit | 10/10 | none | 0.0445555 |
| Qwen2.5-0.5B-Instruct | bf16 | 10/10 | none | 0.0587971 |
| Qwen2.5-3B-Instruct | 4bit | 8/10 | 22, 37 | 2.90071 |
| Qwen2.5-3B-Instruct | 8bit | 9/10 | 27 | 1.29318 |
| Qwen2.5-3B-Instruct | bf16 | 9/10 | 53 | 0.946335 |
| Qwen3.5-0.8B | 4bit | 10/10 | none | 0.0440695 |
| Qwen3.5-0.8B | 8bit | 10/10 | none | 0.0286165 |
| Qwen3.5-0.8B | bf16 | 10/10 | none | 0.034519 |

At fixed B=32, the 4-bit 0.5B control matched on 20/20 repeated batches,
including generated token IDs and recorded logprobs.

With Qwen2.5-3B 4-bit at 128 input tokens, 123 of 170 comparisons matched
across the tested batch sizes and slots. Five of the ten target prompts changed
in at least one placement. At B=32, 20 of 30 comparisons matched across slots
0, 16 and 31. Each slot reused the same ten prompts.

At the same length, batch size and slots, 23 of 30 comparisons matched
for 3B 8-bit and 29 of 30 for 3B BF16. On the 0.5B 4-bit checkpoint, all
ten slot-zero sequences matched at B=32, but only 28 of 30 comparisons
matched across slots at B=16. Both differences involved the same target.

## Token and score agreement

All 101 sequence mismatches occurred with 128-token inputs. On longer
inputs, **7,650 of 7,650** paired runs matched every token ID, but only
**215 of 7,650** also matched every chosen-token logprob. A token-only
regression test would miss score differences in 7,435 pairs.

| Input tokens | Compared pairs | All token IDs match | All IDs and chosen logprobs match |
| ---: | ---: | ---: | ---: |
| 128 | 1,530 | 1,429 | 0 |
| 511 | 1,530 | 1,530 | 58 |
| 512 | 1,530 | 1,530 | 20 |
| 513 | 1,530 | 1,530 | 57 |
| 1,024 | 1,530 | 1,530 | 20 |
| 2,048 | 1,530 | 1,530 | 60 |

Each pair compares one complete target generation with its own solo
reference. The last column requires equal recorded values without a
tolerance at every position. It excludes top-five lists and unreported
logits. The [summary](summary.json) records this count as
`identical_pairs_with_logprobs` for each measured slot and workload.

Each length pools 17 placements for ten prompts across nine checkpoints.
The sweep repeats targets across slots and uses a separate corpus at each
length. These results cannot establish that longer inputs prevent divergence.

The 18 solo generations for each checkpoint, length and prompt agreed on
token IDs and chosen logprobs in all 540 groups. This includes the
standalone reference cell and the solo runs inside the 17 paired cells.

Prompt `p008` on Qwen2.5-3B 4-bit gives a two-request example. The first 22 generated token IDs
matched. All 18 recorded solo sequences were identical. At output index 22
the solo run chose token 279 (` the`). Adding prompt `p009` changed that token
to 264 (` a`) in both positions of the two-request batch. In slot zero the
two tokens exchanged the lead by the same margin, 0.015625 in the reported
logprobs. Both generations reached the 64-token limit. The slot-zero cell is
`78673e2044456ff4402fe41548433df04dc49e5067a1648f8065cebfcbb5ddcb.jsonl`.

## The 512-token boundary

For Qwen2.5-0.5B-Instruct, every generated token matched at 511, 512 and 513
input tokens in all three weight formats. Each length and format contributed
170 comparisons across ten target prompts and 17 larger-batch placements.
The largest absolute differences in chosen-token logprobs were as follows.

| Weights | 511 tokens | 512 tokens | 513 tokens |
| --- | ---: | ---: | ---: |
| 4-bit | 0.02082 | 0.02472 | 0.02280 |
| 8-bit | 0.01127 | 0.01355 | 0.01381 |
| BF16 | 0.05269 | 0.03487 | 0.03133 |

## Measurement environment

The machine had an Apple M2 Max with 32 GiB of unified memory, arm64 macOS
27.2.1 and Python 3.12.7. The engine used stock vLLM-Metal with invariant mode
off, text-only inputs and prefix caching disabled. Sampling used temperature 0,
seed 0, a 64-token output limit and five requested top logprobs. The context
limit was 2,112 tokens and the sequence limit was 64. The KV cache budget was
2 GiB for Qwen2.5-0.5B, 5 GiB for Qwen2.5-3B and 4 GiB for Qwen3.5-0.8B.
The summary JSON records the engine settings resolved for each runtime.

| Package | Measured version |
| --- | --- |
| vLLM | `0.34.0+cpu` |
| vLLM-Metal | `0.34.0` |
| MLX | `0.32.4` |
| MLX-LM | `0.32.3.dev12+g4cfc64784` |
| NumPy | `2.3.5` |

The macOS arm64 vLLM core and CPython 3.12 plugin wheels ran with
Transformers 5.22.2, Hugging Face Hub 2.4.0, PyTorch 2.16.0.dev20261013,
torchvision 0.30.0.dev20261013 and torchaudio 2.11.0.dev20261013.

The runtime record includes the MLX and vLLM-Metal release commits, the MLX-LM
revision, the vLLM build commit and the plugin wheel checksum. [Runtime record](runtime.json)

## Rebuild the reports on CPU

The [workload summary](summary.json) and [per-cell statistics](sweep-report.json.gz)
contain the counts and gaps behind the tables. They exclude prompts and
individual generations. Rebuilding checks the reports against the saved
statistics. Use the measurement recipe below to generate new raw records.

Run from the repository root with Python 3.12 and uv.

```bash
uv run --locked python - <<'PY'
import gzip
import json
from pathlib import Path
from mbi.baseline_report import render_summary
from mbi.sweep_report import CellResult, render_sweep_report

root = Path("results/baseline-2027-01")
summary = json.loads((root / "summary.json").read_bytes())
with gzip.open(root / "sweep-report.json.gz") as stream:
    cells = [CellResult.from_dict(row) for row in json.load(stream)]
assert render_summary(summary).encode() == (root / "summary.md").read_bytes()
assert render_sweep_report(cells).encode() == (root / "sweep-report.md").read_bytes()
print(f"Both reports match across {len(cells)} cells.")
PY
```

## Verify the original measurements

If you have the original measurement directory, run this offline from
the repository root with Python 3.11 or newer.

```bash
python3 -m scripts.verify_baseline runs/baseline-177
```

The verifier checks the recorded SHA-256 digests for both published inputs.
It also checks the original sweep index, 972 cell files, six prompt corpora
and repeat-control file. The combined SHA-256 covers the concatenated
binary file hashes in relative filename order. The verifier rebuilds the
counts, first-divergence histograms, score gaps and repeat controls on CPU
and compares both reports. It leaves the measurement directory untouched.

The raw files include generated text and scores. Keep them local. A new run
has different timestamps and timings, so it cannot pass this exact-file check.

## Reproduce the measurement

Run from the repository root on Apple Silicon. Create a separate environment and
install the release wheels. The plugin pins MLX and MLX-LM. The final install
step applies the dated PyTorch wheels specified in the plugin. If these nightly
wheels are unavailable from the index, use archived wheels of the same versions.

```bash
uv venv --python 3.12.7 .venv-baseline
source .venv-baseline/bin/activate
uv pip install 'https://github.com/vllm-project/vllm/releases/download/v0.34.0/vllm-0.34.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl'
uv pip install 'https://github.com/vllm-project/vllm-metal/releases/download/v0.34.0/vllm_metal-0.34.0-cp312-cp312-macosx_15_0_arm64.whl#sha256=27141e0134e92358b494b3609df3a3f4be611852a9201b34ad7dbc0cbad8029f' \
  'numpy==2.3.5' 'transformers==5.22.2' 'huggingface-hub==2.4.0'
uv pip install -r "$(python -c 'from importlib.metadata import distribution; print(distribution("vllm-metal").locate_file("vllm_metal/requirements-torch.txt"))')"
```

Run the recipe once with one GPU worker. It fetches the pinned checkpoints,
generates each length bucket with the checkpoint tokenizer and then runs
inference offline. To use already-cached revisions without network access,
set `HF_HUB_OFFLINE=1` before starting.

```bash
unset VLLM_BATCH_INVARIANT
PYTHONPATH=. python results/baseline-2027-01/measure.py
```

The recipe writes to `runs/baseline-177/`. Rerun the same command after an
interruption to reuse complete cells with matching manifests. The combined
`raw/index.json` identifies the cell files and `raw/prompts/` holds the exact
prompt corpora. The per-cell rates and Wilson intervals are in
`raw/sweep-report.md`. The workload summary, divergence histograms, logprob gaps
and repeat-control counts are in `summary/summary.md` and `summary/summary.json`.
[Measurement recipe](measure.py)

Replay uses the local output of the recipe, including checkpoint links in
`runs/baseline-177/checkpoints/`. Run from the repository root with the
same environment as the measurement. Replay restores the recorded memory
and scheduler limits. Set text-only mode and offline execution explicitly.
The control lives outside `raw/`, so pass its prompt path explicitly.

```bash
unset VLLM_BATCH_INVARIANT
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_METAL_MULTIMODAL_MODE=text-only
root=runs/baseline-177
cell=78673e2044456ff4402fe41548433df04dc49e5067a1648f8065cebfcbb5ddcb
corpus=928d9f973f77ac2036efe375f3f06c65bbb1660ba85a9cd3165c50c8e2867362
PYTHONPATH=. python -m mbi replay "$root/raw/$cell.jsonl" --out "$root/replay.jsonl"
PYTHONPATH=. python -m mbi replay "$root/control-qwen05-4bit.jsonl" \
  --prompts "$root/raw/prompts/$corpus.jsonl" --out "$root/repeat.jsonl"
```

To regenerate the agreement figure, use the repository's locked development
environment for Matplotlib.

```bash
uv run --locked python -m tools.plot_baseline runs/baseline-177/summary/summary.json \
  --out runs/baseline-177/agreement.png
```
