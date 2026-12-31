---
quadrant: explanation
---

# Should Metal workers enable batch invariance by default?

**Keep it opt-in.** A worker can repeat its own solo answer and still change
the answer users recorded before the switch. The cost also exceeds the
proposed 5% limit.

## Evidence for the decision

On an Apple M2 Max, 4-bit Qwen2.5-0.5B-Instruct matched its own solo
answer in 82 of 100 stock trials and 100 of 100 with fixed projections
and paged decode. **11 of 100 solo answers changed** between modes.
The [worker study][study] used 32-row tiles for the final run.

| Measurement at batch 32 | Stock | Invariant | Time ratio |
| --- | ---: | ---: | ---: |
| 100 requests with different targets, total | 122.49 s | 160.60 s | 1.311× |
| 15 alternating pairs, median per arm | 1.116 s | 1.524 s | 1.364× |

The second ratio is the median of [paired ratios][times]. Its exact 95% interval
was 1.170–1.434×. All 30 calls emitted 2,048 tokens each. This passes
the 1.5× diagnostic budget. Even the lower bound exceeds 1.05×.

To repeat the second measurement, use the [offline worker setup](../reference/invariant-mode.md#offline-vllm-metal-workers)
with vLLM and vLLM-Metal 0.34.0, MLX 0.32.4 and MLX-LM
`0.32.3.dev12+g4cfc64784`. Set `MODEL` to the local 4-bit
`mlx-community/Qwen2.5-0.5B-Instruct-4bit` snapshot at `a5339a4`.

```bash
mbi perf --backend vllm-metal --model "$MODEL" --compare \
  --batch-sizes 32 --max-tokens 64 --warmups 2 --repeats 15 \
  --budget configs/perf-budget.toml --out runs/worker.json
```

## Proposed worker policy

Resolve the mode **once per worker group**, before accepting requests.
A neighbor must never change which projection schedule a request gets.
The engine currently reads an unset `VLLM_BATCH_INVARIANT` as zero.
The engine must preserve whether the setting was supplied before a Metal
default can distinguish these cases. Keep one parser.

- **`0`** keeps the original worker and skips binding.
- **`1`** requires full support. Stop startup with the reason if any worker cannot bind.
- **Unset** enables the mode only for a qualified greedy-only deployment.
  Otherwise keep stock and log the reason once.

Start with offline greedy generation, full attention, uncompressed KV,
prefix caching disabled and a qualified checkpoint, runtime and chip.
The [startup checks](../reference/support-matrix.md) are necessary.
They cannot qualify a configuration on their own. Keep mixed sampling,
speculative decoding and sparse attention outside automatic selection.
If an eligible group fails midway through setup, undo bindings and stop.
Do not serve with different settings across workers.

## Release and rollback

1. During an opt-in release candidate, record each worker's resolved mode,
   reason, operations and versions at startup. Track mismatch counts,
   score coverage, latency and peak memory by configuration. Exclude
   prompts, output text and local paths.
2. Require zero token and chosen-score mismatches against same-mode solo
   at first, middle and last slots, including mixed lengths and early stops.
   Repeat on three physical chip generations. Only M2 Max worker results
   are available here. A virtual GPU kernel check cannot fill the gap.
3. Require the upper 95% median time ratio to stay below 1.05× in each
   workload. Review all changes against stock solo and document the new
   reference before enabling any configuration by default.
4. If any gate regresses, drain the affected workers, set
   `VLLM_BATCH_INVARIANT=0`, restart and verify the stock reference.
   Remove the configuration from automatic selection and file a
   [regression report][bug].

### Draft change after qualification

**Enable batch invariance on qualified Metal workers**

This PR is:

- To resolve an unset flag from the qualified configuration at startup.
- To preserve explicit opt-out and strict opt-in across all workers.
- To test stock rollback, unsupported deployments and mixed request refusal.

Attach the per-chip agreement and latency results before proposing this
change. The [initial implementation](pr-series.md) keeps the default off.

[study]: https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/projection-schedules/README.md
[bug]: https://github.com/LxYuan0420/metal-batch-invariance/issues/new?template=bug.yml
[times]: https://github.com/LxYuan0420/metal-batch-invariance/blob/main/results/dispatch-policy-m2-max.json
