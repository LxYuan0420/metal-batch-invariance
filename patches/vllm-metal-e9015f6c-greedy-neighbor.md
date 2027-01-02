# Does a second request change greedy output?

Apply the [opt-in test](vllm-metal-e9015f6c-greedy-neighbor.patch) to a
disposable engine checkout at `e9015f6c69a3f068c359d06095cfce53c07455a5`.
It uses the engine's spawn fixture and needs no `mbi` imports. Use a local
`mlx-community/Qwen2.5-0.5B-Instruct-4bit` snapshot at `a5339a4`.

```sh
git apply "$MBI_ROOT/patches/vllm-metal-e9015f6c-greedy-neighbor.patch"
METAL_GREEDY_CHECKPOINT="$MODEL" python -m pytest -s -m slow tests/e2e/test_greedy_neighbor.py
```

Without the checkpoint variable the test skips. It verifies that both
requests reached the worker together, checks each schedule twice in the
same engine with prefix caching off, then compares the target's token IDs
and chosen log probabilities. The target runs last in the pair.

On an M2 Max with vLLM 0.36.0+cpu and MLX 0.32.5 the stock engine failed
the token-ID assertion after both repeat checks passed. This is a
reproducer for that configuration. It makes no claim about other releases.

For the positive control, use the same test with this repository on
`PYTHONPATH`. Set `VLLM_BATCH_INVARIANT=1` before importing vLLM in the
child process and add these two arguments to `LLM`:

```python
llm = LLM(
    worker_cls="mbi.vllm_metal_patch.InvariantWorker",
    additional_config={"mbi_ops": ["solo_qmm", "solo_paged"]},
    **options,
)
```

The control passed both comparisons. For a separate scheduler stress case
run `python -m examples.worker_admission --model "$MODEL" --rollover --ops solo_qmm,solo_paged`
from this repository. That test also admits a new request after another finishes.
