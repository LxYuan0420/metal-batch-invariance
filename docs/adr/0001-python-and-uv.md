---
quadrant: explanation
---

# Use Python with a locked uv environment

**Status** — adopted.

Measurement, storage and reports share a Python interface. The fake backend
and CLI must start on a CPU without installing a model runtime. Apple-specific
code loads MLX or the inference engine only when the selected operation needs it.

Declare runtime extras and development tools in `pyproject.toml` and resolve
them in `uv.lock`. CI installs the lock with `uv sync --frozen`. Its Metal job
adds the Metal extra and runs a device check. When reproducing a published
measurement, use the runtime recorded in that result. A project lock alone
cannot identify the engine wheel, hardware or checkpoint used in a study.
[Environment reference](../reference/environment.md)
