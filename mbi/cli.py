"""Command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mbi.backends.fake import FakeBackend
from mbi.batch import parse_batch_sizes
from mbi.prompts import repo_prompts_path
from mbi.runner import run_to_path
from mbi.types import Sampling


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _cmd_run(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mbi")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="sweep batch size and write JSONL")
    run.add_argument("--backend", default="fake", choices=("fake",))
    run.add_argument("--model", default=None)
    run.add_argument("--quantization", default=None)
    run.add_argument("--prompts", type=Path, default=None)
    run.add_argument("--batch-sizes", default="1,2,4,8,16,32,64")
    run.add_argument("--slots", default="0,mid,last")
    run.add_argument("--max-tokens", type=int, default=64)
    run.add_argument("--top-logprobs", type=int, default=5)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--diverge-at", type=int, default=None)
    run.add_argument("--out", type=Path, required=True)
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    prompts = repo_prompts_path() if args.prompts is None else Path(args.prompts)
    out = Path(args.out)
    sampling = Sampling(
        max_tokens=int(args.max_tokens),
        top_logprobs=int(args.top_logprobs),
        seed=int(args.seed),
    )
    diverge_at = None if args.diverge_at is None else int(args.diverge_at)
    backend = FakeBackend(diverge_at=diverge_at)
    _manifest, records = run_to_path(
        backend,
        prompts_path=prompts,
        out=out,
        model=None if args.model is None else str(args.model),
        quantization=None if args.quantization is None else str(args.quantization),
        batch_sizes=parse_batch_sizes(str(args.batch_sizes)),
        slot_spec=str(args.slots),
        sampling=sampling,
        limit=None if args.limit is None else int(args.limit),
    )
    backend.close()
    print(f"wrote {len(records)} generations to {out}")
    return 0
