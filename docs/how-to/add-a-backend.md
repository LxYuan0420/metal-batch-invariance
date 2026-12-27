---
quadrant: how-to
---

# Add a generation backend

1. Implement `Backend` from `mbi/backends/base.py`. Give it a stable name. Its `generate` method accepts a nonempty list of strings and greedy sampling settings. Return one `Completion` per input in the original order.
2. Keep model libraries optional. Load them inside the adapter. Report missing dependencies at the backend boundary. Record the actual token IDs and chosen logprobs. For a backend without top-k distributions, return an empty top-logprob tuple and identify that limitation in the manifest.
3. Register the adapter in `mbi/backends/open.py` and enable it on the CLI commands it supports. When a setting changes the generated output, persist it through the manifest and replay path. Test the bundled fake backend in a base install after changing imports.
4. Add the adapter to the applicable generation contract tests. Use distinguishable prompts to detect a swapped row. Check empty batches, repeatability on a deterministic fixture, and two consecutive calls to `close()`.

```bash
uv run pytest tests/test_backend_contract.py tests/test_replay.py tests/test_public_api.py
```

For a Metal adapter, run its marked tests on a Metal device. Inspect the resolved mode and settings in the generated manifest. [Run schema](../reference/run-schema.md)
