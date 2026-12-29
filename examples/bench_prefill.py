"""Compare masked attention widths and logical MLX-LM prefill caches.

Run with `python -m examples.bench_prefill`. Add --model for a checkpoint
comparison, and --timing to measure fresh-cache prompt processing.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import closing
from dataclasses import asdict
from importlib import import_module
from statistics import median
from time import perf_counter_ns
from typing import Any

import numpy as np
from examples.prefill_cache import compare_caches, prefill
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.manifest import apple_chip, installed_packages
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits
from mbi.microbench.runtime import collect_runtime
from mbi.prompts import build_bucket_prompts, file_sha256, load_prompts, repo_prompts_path

# Qwen2.5-0.5B, with a nine-token prefix beside a sixteen-token prefix.
_BATCH, _Q_HEADS, _KV_HEADS, _DIM = 3, 14, 2, 64
_LIVE, _PADDED = 9, 16
_SEEDS = range(196, 206)
_REPEATS = 7
_TIMING_LENGTHS = (512, 2048)


def causal_mask(query_width: int, key_width: int) -> np.ndarray:
    """Keep the logical key range fixed, even for the discarded query rows."""
    keys = np.arange(key_width)
    return (keys < _LIVE) & (keys[None, :] <= np.arange(query_width)[:, None])


def masked_span(mx: Any, seed: int) -> dict[str, int]:
    """Compare query padding, key padding and masked contents independently."""
    rng = np.random.default_rng(seed)

    def inputs(heads: int) -> Any:
        return mx.array(rng.standard_normal((_BATCH, heads, _LIVE, _DIM)).astype(np.float16))

    q, k, v = inputs(_Q_HEADS), inputs(_KV_HEADS), inputs(_KV_HEADS)

    def evaluate(q_width: int, k_width: int, fill: int = 0) -> np.ndarray:
        def pad(x: Any, width: int) -> Any:
            if width == _LIVE:
                return x
            return mx.pad(x, ((0, 0), (0, 0), (0, width - _LIVE), (0, 0)), constant_values=fill)

        mask = mx.broadcast_to(
            mx.array(causal_mask(q_width, k_width)), (_BATCH, 1, q_width, k_width)
        )
        out = mx.fast.scaled_dot_product_attention(
            pad(q, q_width), pad(k, k_width), pad(v, k_width), scale=1 / math.sqrt(_DIM), mask=mask
        )
        return np.asarray(output_bits(mx, out)[:, :, :_LIVE, :])

    base = evaluate(_LIVE, _LIVE)
    wider = evaluate(_LIVE, _PADDED)
    return {
        "seed": seed,
        "words": int(base.size),
        "key_value_width": int(np.count_nonzero(base != wider)),
        "query_width": int(np.count_nonzero(base != evaluate(_PADDED, _LIVE))),
        "both_widths": int(np.count_nonzero(base != evaluate(_PADDED, _PADDED))),
        "masked_contents": int(np.count_nonzero(wider != evaluate(_LIVE, _PADDED, fill=7))),
    }


def _cost(mx: Any, model: object, prefixes: list[list[int]]) -> dict[str, Any]:
    """Time fresh cache construction and processing of equal-length prefixes."""
    prefill(model, prefixes)
    mx.synchronize()
    samples = []
    for _ in range(_REPEATS):
        start = perf_counter_ns()
        cache = prefill(model, prefixes)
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
    args = parser.parse_args(argv)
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
        },
    }
    if args.model:
        source = repo_prompts_path()
        corpus = load_prompts(source)
        count = len(corpus) if args.limit is None else args.limit
        if not 1 <= count <= len(corpus) or args.batch_size < 2 or count % args.batch_size:
            parser.error("use complete batches of two or more prompts within the bundled corpus")
        with closing(MlxLmBackend(args.model)) as backend:
            model, _, rows = backend.prefill_inputs([p.text for p in corpus[:count]])
            # Generation consumes the final prompt token in the first decode call.
            prefixes = [row[:-1] for row in rows]
            result.update(
                model=args.model,
                mlx_lm=asdict(installed_packages()["mlx-lm"]),
                prompts_sha256=file_sha256(source),
                batch_size=args.batch_size,
                cache=compare_caches(model, prefixes, args.batch_size),
            )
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
                        result["timing"].append(_cost(mx, model, rows[:size]))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
