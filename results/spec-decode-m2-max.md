# Greedy speculative decoding on Apple M2 Max

All eight 24-token outputs matched plain greedy decoding at each batch size
with both proposers. Each probe accepted at least one draft token. Both
proposers also saw rejections. These repeated token patterns exercise
verification and rejection. They do not estimate acceptance on natural text.

| Method | Batch | Exact vs plain | Accepted / drafted |
| --- | ---: | ---: | ---: |
| ngram | 1 | 8/8 | 133/137 |
| ngram | 8 | 8/8 | 133/137 |
| draft_model | 1 | 8/8 | 142/150 |
| draft_model | 8 | 8/8 | 142/150 |

[Output digests and draft counts](spec-decode-m2-max.json) ·
[Probe](../examples/spec_decode.py) ·
[Worker layout tests](../tests/test_invariant_paged.py)

The first fraction compares each request against plain decode at the
same batch size. The second counts draft tokens across those requests.
The driver submits the same eight requests individually and together.
Each prompt repeats a four-token pattern eight times. A fresh worker runs
each method. All requests use temperature zero, seed zero, EOS ignored
and prefix caching off. Logprobs are omitted because even requesting zero
alternatives makes these requests ineligible for Metal speculation.
This test establishes token agreement only.

## Which verification layout works?

A verification step reads the previous token and up to three draft tokens.
With `VLLM_METAL_SPEC_VERIFY_WINDOW=0` the plugin expands them to individual
rows. The rows share the request's pages, but each has its own causal length.
For example, three rows can read 511, 512 and 513 tokens. The fixed kernel
already accepts this layout. Its old dispatch guard rejected the request
because the number of query rows exceeded the number of requests.

The worker now checks the host's cumulative query offsets before dispatching
multiple rows for a request. In a mixed batch a window hint of one can
describe either layout. For three verification rows followed by three
prefill tokens, offsets `[0, 1, 2, 3, 6]` identify three separate causal
lengths. Offsets `[0, 3, 4, 5, 6]` group verification into one segment.
The latter layout cannot supply one length per row. A separate run with
`VLLM_METAL_SPEC_VERIFY_WINDOW=1` on this target selected merged windows
and stopped at the layout check. It contributes no matches to the table.

## Reproduce

Use the [offline worker environment](../docs/reference/invariant-mode.md#offline-vllm-metal-workers).
Set `TARGET` and `DRAFT` to the local snapshots of these 4-bit checkpoints.

- Target `mlx-community/Qwen2.5-3B-Instruct-4bit` at
  `4f83f8f146fdf28b512a06562b671d7af4fab457`.
- Draft `mlx-community/Qwen2.5-0.5B-Instruct-4bit` at
  `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`.

```sh
python -m examples.spec_decode --target "$TARGET" --method plain --out runs/spec/plain.json
python -m examples.spec_decode --target "$TARGET" --method ngram --out runs/spec/ngram.json
python -m examples.spec_decode --target "$TARGET" --method draft_model --draft "$DRAFT" --out runs/spec/draft.json
```

Compare the three files locally.

```sh
python - <<'PY'
import json
from pathlib import Path
from scripts.reproduce_engine import speculative_rows

runs = {}
for name in ("plain", "ngram", "draft"):
    runs.update(json.loads(Path(f"runs/spec/{name}.json").read_bytes()))
print(*speculative_rows(runs), sep="\n")
PY
```

Use new output paths. The driver records the SHA-256 digest of each
complete list of token IDs encoded with Python's default JSON spacing.
The published input combines the three top-level objects. Run
`make check-results` to verify the table from the saved inputs.

The [runtime record](baseline-2027-01/runtime.json) identifies the MLX
0.32.4 and vLLM-Metal 0.34.0 builds and the vLLM core on macOS 27.2.1.
The target worker confirmed fixed 32-row quantized projections and
paged decode. It used 16-token blocks, 2 GiB of KV storage, a 192-token
context limit, a 320-token scheduler budget, and synchronous scheduling.
The n-gram lookup matched two to five tokens. The engine warned that chat
template warmup failed with tokenizer initialization disabled. The probe
passed token IDs directly.
