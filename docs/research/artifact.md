---
quadrant: how-to
---

# Reproduce the worker study

## Check the main result in a minute

From a checkout, use Python 3.11 or newer. No installation, network,
model weights or Apple GPU are needed for this check.

```sh
python3 -S -u -m examples.worker_study
```

The first two **Sequence check failed** messages are expected. The demo
checks the failure codes and exits zero only after all three steps pass.

1. Changing the second output token on the fake backend must fail both
   comparisons. This checks that the CLI detects a known failure.
2. The recorded stock worker must fail on 18 of 100 targets. The recorded
   fixed worker must pass on all 100, including every chosen score.
3. Comparing placements across workers must give 174/200 identical
   sequences. Check the four outcomes in [Figure 1](worker-study.md#1-why-the-old-answers-matter).
   The program recomputes the figure and checks it byte for byte.

If the last line does not confirm all three checks, keep the failing
checkout and inspect it with [the comparison command](../how-to/read-a-report.md#did-the-new-run-preserve-the-old-answers).
Do not update the expected digests to make a failure disappear.

## Verify the artifacts

The program checks the compressed bytes against the [source index][digests]
before reading either archive. Its JSON digest covers only the
`answer_changes` list serialized with Python's `json.dumps` and
`sort_keys=True`. Temporary paths and timestamps are excluded.

| File or value | Expected SHA-256 |
| --- | --- |
| [Stock input][stock] | `b10287567587cd5189295d2967bdc200c64a98d6eae106b49790bec3db2a5cc9` |
| [Fixed input][fixed] | `1ce01e5ea9af10a90bd4efaf4a0e68fa660333e0f48ea3cdab9a75197d18fe3e` |
| Answer changes | `a6b9616109b969f00f4e20dec75758baabb0a2bb4e58c54d07ec1b0e727ca932` |
| [Figure 1](answer-changes.svg) | `492eb996f3ce2a476dad36c856f8297b0425fb221ceab7d18c082540d256345f` |

The wider archive check also verifies the worker ablations, the token
flip, the latency tables and the teacher forward counts. It uses the
locked development environment, including NumPy. Allow two minutes
after installing the dependencies. The first sync may need the network.

```sh
uv sync --frozen --group dev
make check-results
```

To rebuild the reports and figure, run `make reproduce` in a clean
checkout and inspect `git diff`. This command rewrites derived files.
The expected diff is empty.

### Clean checkout test

On an M2 Max running macOS 27.2.1, the quick command took 0.97 seconds
with Python 3.12.7, site packages disabled and no installed copy of
the project in the export. The full archive check took 3.67 seconds
with the locked dependencies. These checks ran from a fresh Git export
without a local run directory or model inputs. The macOS CI job also
runs the quick command after checkout with a three-minute timeout.

## Repeat the hardware experiments

These are planning estimates for one 32 GiB M2 Max. Allow extra time for
environment setup, downloads and compilation. Run one timing experiment
at a time. The [acceptance record][accept] gives the exact checkpoint
revision, package versions and engine settings. The wheel alone does not
install a Metal worker.

| Experiment | Budget | Check |
| --- | ---: | --- |
| Two 100-prompt worker runs | 15 min | 200 target records per mode, 64 generated IDs per row |
| [Four worker configurations][arms] on two corpora | 45 min | 100 short targets and 32 long targets per configuration |
| [Paired generation timing](../rfc/default-on-vllm-metal.md#evidence-for-the-decision) | 45 min | 15 paired ratios, 2,048 output tokens per timed call |
| [Teacher forward][teacher] on one 4-bit checkpoint | 15 min | 6,400 chosen scores and 6,400 recorded full-vector comparisons |

For fresh worker runs, activate the [offline worker environment](../reference/invariant-mode.md#offline-vllm-metal-workers).
Set `MODEL` to the local 4-bit Qwen2.5-0.5B-Instruct snapshot at `a5339a4`.
Use the following commands in that environment.

```sh
export HF_HUB_OFFLINE=1 VLLM_METAL_MULTIMODAL_MODE=text-only
mkdir -p runs/study
for flag in 0 1; do
  VLLM_BATCH_INVARIANT=$flag mbi run --backend vllm-metal --model "$MODEL" \
    --quantization 4bit --batch-sizes 1,32 --slots 0 --limit 100 \
    --max-tokens 64 --out "runs/study/$flag.jsonl" --report "runs/study/$flag.md"
done
mbi report runs/study/1.jsonl --require-identical-scores --report runs/study/fixed.md
mbi compare runs/study/0.jsonl runs/study/1.jsonl --report runs/study/changes.md
```

Confirm that the fixed run records `vllm_metal.paged_decode` and
`vllm_metal.qmm_tile32`. Older workers used 16-row tiles. The [ablation
recipe][arms] includes the separate 512-token corpus. For the teacher
experiment, use the MLX-LM versions from the [recording][teacher] and
run `python -m examples.teacher_forward --model "$MODEL" --out runs/study/teacher.json.gz`.

Compare fresh runs by prompt, placement, IDs and logprobs. Do not expect
fresh files to have the archived hashes. Startup dates, device metadata
and timing differ. Record any score differences even if the IDs agree.
The [study](worker-study.md) explains the limits of each comparison.

[stock]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/acceptance/off.jsonl.gz
[fixed]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/projection-schedules/tile32.jsonl.gz
[digests]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/sources.sha256
[accept]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/acceptance/README.md
[arms]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/worker-ablation/README.md
[teacher]: https://github.com/LxYuan0420/metal-batch-invariance/blob/9c462a1ba730ff5e11699a49b61d79178cd7f7ac/results/rl-parity-m2-max.md
