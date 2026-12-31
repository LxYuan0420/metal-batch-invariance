"""Check the seeded Qwen2 on one Mac at one, two and four ranks."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
from pathlib import Path

_TIMEOUT_SECONDS = 120  # Allow for a cold Metal compilation on each launch.


def run(command: list[str], *, timeout: float = _TIMEOUT_SECONDS) -> str:
    """Capture this launch only and stop its local workers together on timeout."""
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"process exited with code {process.returncode}\n{output}")
        return output


def check(output: str, size: int, reference: str | None) -> str:
    """Require one successful exit and one matching logit digest per rank."""
    ranks = list(range(size))
    # MLX 0.32.5 can exit zero after a worker fails, even after it printed its digest.
    if size > 1:
        completed = re.findall(r"Node with rank (\d+) completed", output)
        if sorted(map(int, completed)) != ranks:
            raise RuntimeError(f"missing clean worker exit at {size} ranks\n{output}")
    results = re.findall(r"^Qwen2 logits (\d+) (\d+) ([0-9a-f]{64})$", output, re.MULTILINE)
    if sorted((int(n), int(r)) for n, r, _ in results) != [(size, r) for r in ranks]:
        raise RuntimeError(f"unexpected set of logits at {size} ranks\n{output}")
    expected = results[0][2] if reference is None else reference
    if any(digest != expected for _, _, digest in results):
        raise RuntimeError(f"logits disagree at {size} ranks, expected {expected}\n{output}")
    return expected


def main() -> None:
    if "MLX_RANK" in os.environ or "MLX_HOSTFILE" in os.environ:
        raise RuntimeError("run the verifier directly, outside mlx.launch")
    worker = [sys.executable, "-m", "examples.tensor_parallel"]
    launcher = str(Path(sys.executable).with_name("mlx.launch"))
    ring = [launcher, "--verbose", "--backend", "ring", "--hosts", "127.0.0.1"]
    reference = None
    for size in (1, 2, 4):
        command = worker if size == 1 else [*ring, "-n", str(size), "--", *worker]
        output = run(command)
        reference = check(output, size, reference)
        print(f"PASS  ranks={size}  logits={reference}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
