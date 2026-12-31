---
quadrant: reference
---

# API stability

## Package versions and deprecations

During 0.x development, minor releases can change public interfaces. Pin the
minor version when integrating the CLI or Python API and read the changelog
before upgrading. Patch releases carry compatible fixes.

Starting with 1.0, public command spellings, Python import paths, call
signatures and documented behavior stay compatible across minor and patch
releases. Removing an interface or making an incompatible change requires a
major release and at least one full minor release of advance warning. During
that period the old interface still works. A deprecated Python call emits
`DeprecationWarning` at the caller. A deprecated CLI invocation warns on
stderr. The changelog gives the replacement and migration steps.

Provisional interfaces can evolve in a minor release, including after 1.0.
Pin the package version when depending on their exact behavior or output.

## CLI

Use `mbi` or `python -m mbi`. The top level and every subcommand accept `-h`
and `--help`. Positional arguments appear in calling order below. Command
help shows which options take values and lists the available choices.

| Public command and positional arguments | Required options | Optional options |
| --- | --- | --- |
| `run` | `--out` | `--backend`, `--model`, `--quantization`, `--prompts`, `--batch-sizes`, `--max-num-seqs`, `--slots`, `--max-tokens`, `--top-logprobs`, `--seed`, `--limit` or `--target`, `--repeat-control`, `--diverge-at`, `--report`, `--ops` |
| `replay RUN` | `--out` | `--prompts` |
| `sweep CONFIG` | `--out` | — |
| `sweep-report DIRECTORY` | — | — |
| `report RUN` | `--report` | `--json`, `--plots`, `--require-identical`, `--require-identical-scores`, `--require-repeatable` |
| `compare REFERENCE CANDIDATE` | `--report` | `--against-solo`, `--text`, `--json`, `--plots`, `--require-identical`, `--require-identical-scores` |

| Provisional measurement command | Required options | Optional options |
| --- | --- | --- |
| [`rl-check SAMPLER TRAINER`](../how-to/check-token-scores.md) | — | `--plot` |
| `perf` | `--out` | `--backend`, `--model`, `--prompts`, `--batch-sizes`, `--max-tokens`, `--warmups`, `--repeats`, `--ops`, `--mode` or `--compare`, `--report`, `--plot` |
| `bench` | `--out` | `--op`, `--m-range`, `--compare-locked`, `--quick`, `--repeats` |
| [`qsa`](../how-to/check-qsa.md) | — | `--timing-pairs`, `--out`, `--require-invariant` |
| `bisect` | `--out` | `--backend`, `--model`, `--granularity`, `--prompts`, `--prompt-index`, `--batch-size`, `--slot`, `--diverge-at`, `--tol` |

The provisional standalone command `python -m mbi.spec generate` writes and
checks the versioned [kernel reference vectors](invariance-spec.md).

`bench --op row_ops` writes a JSON measurement file and a sibling Markdown table.

`bench --op all_sum` writes one JSON file from rank zero for the
[MLX ring study](backend-support.md#check-mlx-ring-reductions).

The base install runs the fake backend and reads reports using the standard
library. Plot options need matplotlib. The MLX backend, operator benchmarks
and greedy sampler need MLX on Apple Silicon. The engine backend needs its
own installed plugin. The provisional numerical references use NumPy.

The targeted `bench --op sdpa` study writes JSON and a sibling Markdown table.

Report JSON, Markdown tables and figures are unversioned, including those
produced by the public reporting commands. Their fields, columns and layout
may change. Use the run JSONL contract for long-lived data integrations.

## Python

- **Package version.** Read `mbi.__version__`.
- **Registry.** `mbi.invariant.__all__` exposes `ENV_VAR`, `KNOWN_OPS`,
  `SupportsFn`, `OpReplacement`, `InvariantRegistry` and `env_requested`.
  It also exposes the process-wide registry's methods as functions. Those
  same public methods on `InvariantRegistry` are `register`, `unregister`,
  `registered_ops`, `get`, `supports`, `enable`, `disable`, `is_enabled`,
  `snapshot`, `use_invariant` and `init_batch_invariance`. [Registry usage](invariant-mode.md)
- **Greedy sampling.** Import `greedy_sample`, `GreedySample` and `supports`
  from `mbi.invariant.sampling`. A `GreedySample` exposes `token_ids`,
  `centered_logits` and `chosen_logprobs`. [Sampling semantics](../explanation/sampling.md)
- **Provisional kernel helpers.** Import `tile_spans` and `kv_chunks` from
  `mbi.kernels.plan`. In `mbi.kernels.reference`, use `sequential_matmul` for a
  float64 reference or `sequential_fma32` to [check each rounding step](../explanation/rca-dense-matmul.md#check-the-reduction-order).
  Use `fixed_paged_decode` from `mbi.kernels.paged_decode` for one-token attention.
  Metal callers can import `locked_matmul`, `split_k_matmul`,
  [`padded_matmul`](../explanation/design-splitk.md#fixed-native-tiles) and their
  capability predicate `supports_matmul` from `mbi.kernels.metal_ops`. Compare quantized projections with
  `invariant_qmm` from `mbi.kernels.quantized`. The default mode is `affine`.
  The [split-K strategy](../explanation/design-splitk.md) supports 4- and 8-bit affine weights.
  For `mxfp4`, `mxfp8` and `nvfp4`, pass the matching `mode` and omit group
  biases. See [weight formats](invariant-mode.md#check-weight-formats). Keep `tile_rows` fixed
  across inputs. Its default is 16. The [worker schedule](invariant-mode.md#offline-vllm-metal-workers)
  is selected separately.
  Other Python modules and unlisted names are implementation details.

## Run files

Run JSONL uses its own `MAJOR.MINOR` version in the manifest's `schema_version`
field. A schema minor adds features while preserving readability of older
files in that major. An incompatible file-format change requires a new schema
major. Today's writer emits `"1.4"`. The reader accepts `"1.0"` through
`"1.4"` and treats the legacy integer `1` as `"1.0"`. It rejects a newer
minor or an unknown major. Upgrade the reader before consuming files from a
newer schema. [Run JSONL schema](run-schema.md)
