"""Run the eight-slot llama.cpp audit on a local GGUF checkpoint."""

from __future__ import annotations

import argparse
import re
import shutil
import socket
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path

from mbi.cli import main as mbi

HOST = "127.0.0.1"
STARTUP_SECONDS = 120  # Allow a cold Metal library load.
SLOTS = 8
CONTEXT_PER_SLOT = 1024
GPU_LAYERS = 99  # Request full offload of the 25-layer test checkpoint.
DEBUG_LEVEL = 4  # b4713 logs individual decode slots at this level.


def decode_widths(lines: Iterable[bytes]) -> Counter[int]:
    """Count b4713 batches with one decode token per distinct slot and no prefill."""
    counts: Counter[int] = Counter()
    slots: set[bytes] = set()
    for line in lines:
        token = re.match(rb"slot update_slots: id +(\d+) \| task \d+ \| slot decode token,", line)
        if token:
            slots.add(token[1])
        batch = re.match(rb"srv +update_slots: decoding batch, n_tokens = (\d+)", line)
        if batch:
            if slots and len(slots) == int(batch[1]):
                counts[len(slots)] += 1
            slots.clear()
    return counts


def wait_ready(server: subprocess.Popen[bytes], port: int) -> None:
    """Wait for this process to finish loading its weights."""
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit("llama-server exited during startup. Check server.log.")
        with closing(HTTPConnection(HOST, port, timeout=2)) as conn:
            try:
                conn.request("GET", "/health")
                if conn.getresponse().status == 200:
                    return
            except ConnectionRefusedError:
                pass  # The listener starts after the process.
        time.sleep(0.25)
    raise SystemExit("Timed out loading the model. Check server.log.")


def main() -> int:
    """Start a loopback-only server and save one report in a fresh directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="path to the local GGUF file")
    parser.add_argument("--limit", type=int, default=100, help="number of target prompts")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("provide a local GGUF file")
    if args.limit < 1:
        parser.error("--limit must be positive")
    if not shutil.which("llama-server"):
        parser.error("put llama-server on PATH")
    Path("runs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir="runs", prefix="llama-slots-"))
    print(f"Saving report and server log in {out}", flush=True)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    command = [
        "llama-server",
        "--host",
        HOST,
        "--port",
        str(port),
        "--no-webui",
        "-m",
        str(args.model.resolve()),
        "-a",
        args.model.stem,
        "-c",
        str(CONTEXT_PER_SLOT * SLOTS),
        "-ngl",
        str(GPU_LAYERS),
        "-np",
        str(SLOTS),
        "--cont-batching",
        "--log-verbosity",
        str(DEBUG_LEVEL),
    ]
    log = out / "server.log"
    with (
        log.open("wb") as stream,
        subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT) as server,
    ):
        try:
            wait_ready(server, port)
            result = mbi(
                [
                    "run",
                    "--backend=http",
                    f"--base-url=http://{HOST}:{port}/v1",
                    f"--model={args.model.stem}",
                    "--http-mode=text",
                    f"--batch-sizes=1,4,{SLOTS}",
                    "--slots=0",
                    "--max-tokens=16",
                    f"--limit={args.limit}",
                    "--repeat-control=1",
                    f"--out={out / 'slots.jsonl'}",
                    f"--report={out / 'slots.md'}",
                ]
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
    if result:
        return result
    with log.open("rb") as lines:
        counts = decode_widths(lines)
    if counts:
        print("Decode steps by active slots", dict(sorted(counts.items())))
    if not counts[SLOTS]:
        print("No eight-slot decode confirmed. Check the server version and log.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
