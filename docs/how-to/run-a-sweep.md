---
quadrant: how-to
---

# Run and resume a sweep

From a checkout, use the quick configuration to verify the sweep and reporting pipeline.

```bash
uv run mbi sweep configs/quick.toml --out runs/quick
uv run mbi sweep-report runs/quick
```

The quick configuration uses a fake model, two input lengths, B=1 and B=4. The three requested slots collapse to one at B=1. A complete first run measures eight cells. Run the first command again in the same directory to reuse all eight.

Open `runs/quick/sweep-report.md`. Six cells compare a batched run with its solo reference. The other two contain only the solo run. In `sweep-report.json` those references have zero pairs and `null` for the rate, confidence bounds and score gap. Repeat controls still count independent reruns.

`index.json` names the measured files. Keep the adjacent `prompts/` directory with the run when moving or replaying it.

Local checkpoint paths start from the directory where you run the command.
The sweep records the resolved directory, so switching a symlink to a
different checkpoint starts a new measurement. If you replace weights
inside the same directory, choose a new output directory. Check the
recorded paths for private names before sharing a run.

For a model sweep, copy the TOML configuration and set the backend, checkpoint mapping, quantization labels and length buckets. Install the selected backend first. Changing the prompt corpus, configuration or recorded runtime can produce new cells. [Measurement specification](../SPEC.md)
