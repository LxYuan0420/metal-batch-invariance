---
quadrant: explanation
---

# How a batch comparison moves through the harness

A comparison asks whether the same prompt produces the same generated tokens when
its batch size, slot or neighbors change. The backend sees a list of prompts. Only
the harness knows which one is the probe.

```text
run / sweep / replay
        |
        v
prompt corpus + sampling settings
        |
        v
batch assembly  ------>  generation backend
        |                      |
        |                 ordered completions
        v                      v
           runner + manifest
                  |
             store / JSONL
                  |
       metrics / reports / plots

bench ------> operator fixtures ------> raw output-word comparisons
bisect -----> observed activations ---> first differing location
```

| If you are changing… | Start here | Contract to preserve |
| --- | --- | --- |
| Which rows the model sees | `mbi/batch.py`, `mbi/runner.py` | The probe keeps its identity when its physical slot changes. The backend returns one completion per input in order. |
| How a model runs | `mbi/backends/base.py` and the backend implementation | Keep optional runtimes behind the backend boundary. Record which observations the runtime actually returns. |
| How a measurement survives a restart | `mbi/manifest.py`, `mbi/store.py`, `mbi/sweep.py`, `mbi/replay.py` | A saved cell identifies its inputs and runtime. Read older supported manifests and verify a replay's prompt corpus. |
| What a difference means | `mbi/metrics.py`, `mbi/report.py`, `mbi/sweep_report.py` | Compare the same probe under the stated conditions. Report trial counts and retain missing observations. |
| Where the difference starts | `mbi/bisect.py`, `mbi/hooks.py`, `mbi/microbench/` | The layer tool reports a location. The operator benchmark controls the inputs and compares the output words. |
| How to substitute an operator | `mbi/invariant/`, `mbi/kernels/` | The registry owns activation and restoration. The candidate owns its supported shapes, dtypes and numerical behavior. |

Follow one saved record through the [run schema](reference/run-schema.md), or
use the [kernel guide](how-to/add-a-kernel.md) to follow a measured counterexample.

## Architecture decisions

- [Python and uv](adr/0001-python-and-uv.md) explains the base installation and runtime extras.
- [Bitwise comparison](adr/0002-bitwise-comparison.md) defines the kernel test and the separate accuracy check.
- [Quantized projection strategies](adr/0003-quantized-projection.md) records what the fixed-tile and dequantized candidates must establish.
- [Invariant mode activation](adr/0004-invariant-flag.md) distinguishes a requested mode from the operations actually replaced.
