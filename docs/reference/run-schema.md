---
quadrant: reference
---

# Run JSONL schema

Readers also accept gzip-compressed runs, including the [archived worker
comparison](../how-to/read-a-report.md#did-the-new-run-preserve-the-old-answers).
The uncompressed size of a gzip input must be at most 16 MiB. Writers
continue to produce plain JSONL.

Every `mbi run` and `mbi replay` writes one UTF-8 JSONL file atomically (write to a sibling temporary file, then replace):

- Line 1: one `manifest` record describing the inputs, environment, and resolved backend settings.
- Lines 2+: one `generation` record per measured `(prompt, batch_size, slot)` triple.

Writers reject non-finite floats (`NaN`, `Infinity`, `-Infinity`). If serialization fails, any existing file at the destination path is left intact.

Readers require finite JSON numbers for numeric fields. Integer fields such as
token IDs and batch sizes reject decimals, quoted numbers and booleans.

## Schema versioning

The manifest carries `schema_version` as `"MAJOR.MINOR"`. The current version is `"1.6"`.

Reader rules in `mbi/store.py`:

- **Legacy integer `1` and `"1.0"`:** accepted as minor `0` of major `1` (normalized to `"1.0"`). Missing optional fields (`notes`, `engine`, `fake`) default cleanly (`notes` defaults to `["partial_kl=unavailable"]` for `mlx-lm`, else `[]`; `engine` and `fake` default to `null`).
- **Versions `"1.1"` through `"1.6"`** are accepted.
- **Unknown major version (for example `2`, `"2.0"`):** rejected with `ValueError`.
- **Newer minor version on major `1` (for example `"1.7"`):** rejected with `ValueError` so a reader does not silently drop newer semantics.
- **Malformed values (`bool`, `float`, `0`, negative, non-numeric strings):** rejected with `ValueError`.

## Manifest record (`record_type = "manifest"`)

| Field | Type | Since | Description |
| --- | --- | --- | --- |
| `record_type` | `"manifest"` | 1.0 | Discriminator for line 1. |
| `schema_version` | `string` (legacy `1`) | 1.0 | Schema version (`"1.6"` for new runs). |
| `created_at` | `string` | 1.0 | UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SSZ`). |
| `mbi_version` | `string` | 1.0 | Installed `metal-batch-invariance` version. |
| `backend` | `string` | 1.0 | Backend name (`"fake"`, `"mlx-lm"`, `"vllm-metal"`, `"http"`). |
| `model` | `string \| null` | 1.0 | Model identifier or local checkpoint path. New MLX-LM and vLLM-Metal runs record resolved absolute directories. Replay older relative paths from the original working directory. |
| `quantization` | `string \| null` | 1.0 | Optional quantization label passed on the CLI. |
| `batch_sizes` | `list[int]` | 1.0 | Nonempty list of unique positive integers in execution order. |
| `slots` | `string` | 1.0 | Slot specification (for example `"0,mid,last"`). |
| `limit` | `int \| null` | 1.0 | Optional positive cap on target prompts. Fillers can come from anywhere in the file. |
| `target_id` | `string` (optional) | 1.6 | Exact nonempty `prompt_id` of one target. Requires `limit: null` and `prompt_count: 1`. Writers omit this field when no ID is selected. |
| `sampling` | `object` | 1.0 | Greedy decoding parameters (`temperature`, `max_tokens`, `top_logprobs`, `seed`). |
| `prompt_seed` | `int` | 1.0 | LCG seed for the canonical prompt generator. |
| `prompt_count` | `int` | 1.0 | Number of target prompts measured. |
| `prompts_sha256` | `string` | 1.0 | SHA-256 of the full prompt file as read for generation, including whitespace and filler prompts beyond `--limit`. |
| `python` | `string` | 1.0 | Python version string. |
| `platform` | `string` | 1.0 | Full platform string. |
| `system` | `string` | 1.0 | OS name (`Darwin`, `Linux`, ...). |
| `machine` | `string` | 1.0 | CPU architecture (`arm64`, `x86_64`, ...). |
| `chip` | `string \| null` | 1.0 | Apple chip brand string from `sysctl`, or `null`. |
| `packages` | `map[str, object]` | 1.0 | Tracked package versions and git commits (`{"version": str \| null, "commit": str \| null}`). |
| `env` | `map[str, str]` | 1.0 | Process env vars starting with `VLLM_`, `MLX_`, or `MBI_` (`VLLM_API_KEY` redacted). |
| `notes` | `list[str]` | 1.0 | Run-level capability notes (for example `["partial_kl=unavailable"]`). |
| `engine` | `object` (optional) | 1.0 | Resolved vLLM engine settings (present on `vllm-metal` runs only). |
| `repeat_control` | `int` | 1.2 | Additional fixed-batch calls per measurement. Defaults to zero in earlier files. |
| `invariant` | `object` | 1.3 | Effective run mode (`enabled`) and sorted names of installed replacements (`swapped_ops`). Earlier runs use stock mode. |
| `fake` | `object` (optional) | 1.1 | Synthetic divergence settings (`diverge_at`, `diverge_from_batch`, `slot_flip`) on `fake` runs. |

HTTP runs include a required `http` object with the API `base_url`, response `mode`, distinct `servers` (HTTP Server headers), and distinct `fingerprints` (returned system fingerprints). Empty lists mean the server supplied no such metadata.

### Metal source checkouts

If `PYTHONPATH` selects a different `vllm_metal` checkout from the installed
distribution, `packages` records the active checkout's Git HEAD and leaves
its version null. Use a clean checkout. The commit does not describe local
edits or prove which native binary was built.

A source export without a Git revision or matching install produces a
warning and two null fields. A Metal sweep measures these cells again
because two unversioned exports can have the same manifest. Use a fresh
output directory to retain both runs.

### `engine` object (`vllm-metal` runs)

| Field | Type | Description |
| --- | --- | --- |
| `model` | `string` | Resolved model identifier from vLLM's `model_config`. |
| `dtype` | `string` | Resolved model dtype string. |
| `max_model_len` | `int` | Resolved maximum sequence length. |
| `max_num_seqs` | `int` | Model-runner sequence capacity. |
| `max_num_active_seqs` | `int` | Effective scheduler RUNNING admission limit. |
| `max_num_batched_tokens` | `int` | Model-runner token capacity per step. |
| `max_num_scheduled_tokens` | `int` | Effective scheduler token budget per step. |
| `logprobs_mode` | `string` | Effective vLLM logprob mode (for example `"raw_logprobs"`). |
| `enable_chunked_prefill` | `bool` | Whether chunked prefill was active. |
| `enable_prefix_caching` | `bool` | Resolved prefix-caching flag (must be `false`). |
| `notes` | `list[str]` | Engine-level observations such as top-logprobs shortfalls. |

### `fake` object (`fake` runs)

| Field | Type | Description |
| --- | --- | --- |
| `diverge_at` | `int \| null` | Token index flipped when batch size reaches `diverge_from_batch`, or `null`. |
| `diverge_from_batch` | `int` | Minimum batch size (`>= 2`) at which synthetic divergence triggers. |
| `slot_flip` | `int \| null` | Specific batch slot flipped, or `null` for all slots. |

Legacy `1.0` `fake` manifests predate this object; replaying them uses the original default settings. Replay emits a warning when those settings produce different token IDs from the legacy recording.

## Generation record (`record_type = "generation"`)

| Field | Type | Description |
| --- | --- | --- |
| `record_type` | `"generation"` | Discriminator for generation lines. |
| `prompt_id` | `string` | Prompt identifier (for example `"p000"`). |
| `prompt_index` | `int` | Zero-based index inside the prompt file. |
| `slot` | `int` | Zero-based row slot occupied inside the batch. |
| `batch_size` | `int` | Total number of prompts submitted in the call. |
| `token_ids` | `list[int] \| null` | Generated IDs, or null when the server supplies only token pieces or text. |
| `chosen_logprobs` | `list[float \| null]` | Chosen-token log-probabilities, one per observed token when available. HTTP runs use null for an unavailable step and an empty list when the entire field is absent. |
| `top_logprobs` | `list[list[object]]` | Empty (`[]`) or one list per step of `{"token_id": int, "logprob": float}`. |
| `text` | `string` | Decoded completion text. |
| `latency_s` | `float` | Wall-clock seconds for the batched `generate` call. |
| `output_tokens` | `int` | Number of output tokens. Text-only runs use the server’s `usage.completion_tokens`. |
| `prompt_tokens` | `int \| null` | Optional prompt token count. Replay preserves the source bucket length when all rows have the same count. It does not retokenize the corpus to compute this field. |

HTTP generations record `comparison_basis` as `token_ids`, `token_pieces`, or `text`. A piece-based record includes the exact wire strings in `token_pieces`. When the server keys top alternatives by piece, `top_piece_logprobs` stores one mapping per step. Text-only records cannot locate a divergent token or supply logprob statistics.

When enabled, each generation stores a `repeat_control` object.
`trials` counts additional calls with the same inputs. `matches` counts
trials in which every row matched the original call in order. Since 1.5,
`target_matches` counts trials in which the selected slot matched.
Both checks compare text, token IDs, chosen logprobs and top-k entries,
including the bits of normalized Python floats. The counts satisfy
`matches <= target_matches <= trials`. Absent or null target counts mean
that the target was not measured separately. `latency_s` measures only
the original call.

## Replaying a run

For quantized Metal workers, `vllm_metal.qmm` preserves the original
16-row schedule and `vllm_metal.qmm_tile32` selects 32 rows. Replay uses
one schedule for every batch size. The operation name also distinguishes
sweep cells that otherwise have the same settings. A worker ablation can
record a projection without `vllm_metal.paged_decode`, or decode alone.
Replay selects exactly the recorded operations and checks the worker reply.

Projection ablation records the chosen schedule. For dense layers,
`mlx_lm.matmul` selects sequential accumulation and `mlx_lm.matmul_tile32`
selects fixed 32-row tiles. For packed layers the choices are `mlx_lm.qmm`
and `mlx_lm.solo_qmm`. Replay restores the recorded choices and keeps
stock sampling. See [projection comparisons](invariant-mode.md#compare-projection-replacements).

HTTP replay restores the response mode and requires an explicit `--base-url` to select the prompt destination.

`mbi replay RUN.jsonl --out NEW.jsonl [--prompts PATH]` rebuilds `backend`, `model`, `quantization`, `sampling`, `batch_sizes`, `slots`, `limit`, `target_id`, `fake` settings (for `fake`), and `max_num_seqs` (for `vllm-metal`) from line 1 of `RUN.jsonl`:

1. Rejects `RUN.jsonl` and `--out` pointing to the same file (including relative aliases, symlinks, and hard links).
2. Validates `schema_version` before parsing the rest of the manifest.
3. Looks for the prompt file in order of priority. An explicit `--prompts PATH` takes precedence. Next comes `<run-dir>/prompts/<prompts_sha256>.jsonl` when the digest has 64 hex digits and the file stays inside `<run-dir>/prompts/`. Otherwise replay uses `data/prompts.jsonl`. Replay verifies the digest before opening the backend and uses those same bytes for generation.
4. Compares recorded `packages` against currently installed packages and warns on every drifted package (standard error in the CLI, the internal `VersionDriftWarning` category in Python) without suppressing backend warnings.
5. Restores the recorded invariant mode and checks the installed operation names before generating. A missing or extra replacement fails replay. Earlier schema versions replay in stock mode.
6. Writes a fresh JSONL file atomically with current timestamps, installed package metadata, and the current schema version.
