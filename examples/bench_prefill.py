"""Compare masked attention widths and logical MLX-LM prefill caches.

Run with `python -m examples.bench_prefill`. Add --model for a checkpoint
comparison and --timing to measure fresh-cache prompt processing.
Add --fixed-projections to hold projection shapes constant, and --pad-short
to keep fresh prefixes on the full attention path.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import ExitStack, closing
from dataclasses import asdict
from importlib import import_module
from statistics import median
from time import perf_counter_ns
from typing import Any

import numpy as np
from examples.prefill_cache import FULL_ATTENTION_WIDTH, compare_caches, prefill
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.manifest import apple_chip, installed_packages
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits
from mbi.microbench.runtime import collect_runtime
from mbi.prompts import build_bucket_prompts, file_sha256, load_prompts, repo_prompts_path

# Qwen2.5-0.5B, with a nine-token prefix beside a sixteen-token prefix.
_BATCH, _Q_HEADS, _KV_HEADS, _DIM = 3, 14, 2, 64
_LIVE, _PADDED = FULL_ATTENTION_WIDTH, 16
_SEEDS = range(196, 206)
_REPEATS = 7
_TIMING_LENGTHS = (512, 2048)


def causal_mask(query_width: int, key_width: int, live: int = _LIVE) -> np.ndarray:
    """Keep the logical key range fixed, even for the discarded query rows."""
    keys = np.arange(key_width)
    return (keys < live) & (keys[None, :] <= np.arange(query_width)[:, None])


def masked_span(mx: Any, seed: int, live: int = _LIVE) -> dict[str, int]:
    """Compare query padding, key padding and masked contents independently."""
    rng = np.random.default_rng(seed)

    def inputs(heads: int) -> Any:
        return mx.array(rng.standard_normal((_BATCH, heads, live, _DIM)).astype(np.float16))

    q, k, v = inputs(_Q_HEADS), inputs(_KV_HEADS), inputs(_KV_HEADS)

    def evaluate(q_width: int, k_width: int, fill: int = 0) -> np.ndarray:
        def pad(x: Any, width: int) -> Any:
            if width == live:
                return x
            return mx.pad(x, ((0, 0), (0, 0), (0, width - live), (0, 0)), constant_values=fill)

        mask = mx.broadcast_to(
            mx.array(causal_mask(q_width, k_width, live)), (_BATCH, 1, q_width, k_width)
        )
        out = mx.fast.scaled_dot_product_attention(
            pad(q, q_width), pad(k, k_width), pad(v, k_width), scale=1 / math.sqrt(_DIM), mask=mask
        )
        return np.asarray(output_bits(mx, out)[:, :, :live, :])

    base = evaluate(live, live)
    wider = evaluate(live, _PADDED)
    return {
        "seed": seed,
        "words": int(base.size),
        "key_value_width": int(np.count_nonzero(base != wider)),
        "query_width": int(np.count_nonzero(base != evaluate(_PADDED, live))),
        "both_widths": int(np.count_nonzero(base != evaluate(_PADDED, _PADDED))),
        "masked_contents": int(np.count_nonzero(wider != evaluate(live, _PADDED, fill=7))),
    }


def _cost(
    mx: Any, model: object, prefixes: list[list[int]], *, pad_short: bool = False
) -> dict[str, Any]:
    """Time fresh cache construction and processing of equal-length prefixes."""
    prefill(model, prefixes, pad_short=pad_short)
    mx.synchronize()
    samples = []
    for _ in range(_REPEATS):
        start = perf_counter_ns()
        cache = prefill(model, prefixes, pad_short=pad_short)
        mx.synchronize()
        samples.append(perf_counter_ns() - start)
        del cache
    length = len(prefixes[0])
    return {
        "batch_size": len(prefixes),
        "prefix_tokens": length,
        "samples_ns": samples,
        "tokens_per_second": len(prefixes) * length * 1e9 / median(samples),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="use MLX CPU for diagnosis")
    parser.add_argument("--model", help="local MLX-LM checkpoint or model ID")
    parser.add_argument("--batch-size", type=int, default=4, help="cache comparison batch size")
    parser.add_argument("--limit", type=int, help="number of bundled prompts to compare")
    parser.add_argument("--timing", action="store_true", help="time 512 and 2048 token prefixes")
    parser.add_argument(
        "--fixed-projections", action="store_true", help="use fixed dense and affine projections"
    )
    parser.add_argument(
        "--pad-short",
        action="store_true",
        help="pad fresh prefill to at least nine query positions",
    )
    args = parser.parse_args(argv)
    if (args.fixed_projections or args.pad_short) and (not args.model or args.cpu):
        parser.error("--fixed-projections and --pad-short require --model on Metal")
    if not args.model and (args.timing or args.limit is not None):
        parser.error("--timing and --limit require --model")
    if not args.cpu:
        available, reason = metal_status()
        if not available:
            parser.error(reason)
    mx = import_module("mlx.core")
    mx.set_default_device(mx.cpu if args.cpu else mx.gpu)
    runtime = collect_runtime({} if args.cpu else mx.device_info(mx.gpu))
    result: dict[str, Any] = {
        "device": str(mx.default_device()),
        "chip": apple_chip(),
        "runtime": asdict(runtime),
        "numpy_version": np.__version__,
        "attention": {
            "batch": _BATCH,
            "query_heads": _Q_HEADS,
            "kv_heads": _KV_HEADS,
            "head_dim": _DIM,
            "dtype": "float16",
            "live": _LIVE,
            "padded": _PADDED,
            "mismatched_words": [masked_span(mx, seed) for seed in _SEEDS],
            "below_boundary": {
                "live": _LIVE - 1,
                "mismatched_words": [masked_span(mx, seed, _LIVE - 1) for seed in _SEEDS],
            },
        },
    }
    if args.model:
        source = repo_prompts_path()
        corpus = load_prompts(source)
        count = len(corpus) if args.limit is None else args.limit
        if not 1 <= count <= len(corpus) or args.batch_size < 2 or count % args.batch_size:
            parser.error("use complete batches of two or more prompts within the bundled corpus")
        with closing(MlxLmBackend(args.model)) as backend, ExitStack() as stack:
            model, _, rows = backend.prefill_inputs([p.text for p in corpus[:count]])
            if args.fixed_projections:
                plan = backend.projections()
                stack.enter_context(plan.use(plan.select(())))
                result["fixed_projections"] = plan.active
            # Generation consumes the final prompt token in the first decode call.
            prefixes = [row[:-1] for row in rows]
            result.update(
                model=args.model,
                mlx_lm=asdict(installed_packages()["mlx-lm"]),
                prompts_sha256=file_sha256(source),
                batch_size=args.batch_size,
                pad_short=args.pad_short,
                cache=compare_caches(model, prefixes, args.batch_size, pad_short=args.pad_short),
            )
            if args.fixed_projections:
                backend.projections().check_generation()
            if args.timing:
                # Offset mapping needs a callable tokenizer. MLX-LM's wrapper lacks __call__.
                tokenizer = import_module("transformers").AutoTokenizer.from_pretrained(args.model)
                result["timing"] = []
                for length in _TIMING_LENGTHS:
                    prompts = build_bucket_prompts(length, args.batch_size, tokenizer=tokenizer)
                    _, _, rows = backend.prefill_inputs([p.text for p in prompts])
                    if any(len(row) != length for row in rows):
                        raise ValueError("tokenized timing prefix has the wrong length")
                    for size in (1, args.batch_size):
                        result["timing"].append(
                            _cost(mx, model, rows[:size], pad_short=args.pad_short)
                        )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
