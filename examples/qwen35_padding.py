"""Isolate one masked decode attention call on Qwen3.5-0.8B-4bit.

Run in a separate process with MLX-LM 0.32.2. The diagnostic temporarily
intercepts the attention function shared by Qwen3.5 and Qwen3 Next.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from importlib import import_module
from typing import Any, cast
from unittest.mock import patch

import numpy as np
from mbi.backends.mlx_lm import MlxLmBackend
from mbi.batch import assemble_batch
from mbi.metrics import first_divergence
from mbi.microbench.mlx_eval import output_bits
from mbi.prompts import load_prompts, repo_prompts_path
from mbi.types import Completion, Sampling

# First differing attention output on p002 after fixing all affine projections.
_TARGET, _BATCH, _LAYER = 2, 8, 19


def probe(model_path: str) -> None:
    """Compare the native row, an isolated padded row and its valid KV span."""
    mx = import_module("mlx.core")
    attention = import_module("mlx_lm.models.qwen3_next")
    sdpa = attention.scaled_dot_product_attention
    corpus = load_prompts(repo_prompts_path())
    batch = list(assemble_batch(corpus, _TARGET, _BATCH, 0))
    with closing(MlxLmBackend(model_path)) as backend:
        model, _, rows = backend.generation_inputs(batch)
        live = len(rows[0])
        target = cast(Any, model).layers[_LAYER].self_attn.v_proj
        plan = backend.projections()

        def capture(case: str) -> tuple[int, list[np.ndarray], np.ndarray, Completion]:
            captured = []
            selected = False

            def observe(layer: Any, op: str, x: Any) -> None:
                nonlocal selected
                selected = layer is target and x.shape[1] == 1 and not captured

            def inspect(q: Any, k: Any, v: Any, *, cache: Any, scale: float, mask: Any) -> Any:
                output = sdpa(q, k, v, cache, scale, mask)
                if not selected:
                    return output
                valid = np.arange(k.shape[2]) >= k.shape[2] - live
                if not np.array_equal(np.asarray(mask[0, 0, 0]), valid):
                    raise ValueError("expected a left-padded first decode mask")
                width = live if case == "trimmed" else k.shape[2]
                if case in ("padded", "trimmed"):
                    row = sdpa(
                        q[:1],
                        k[:1, :, -width:],
                        v[:1, :, -width:],
                        cache,
                        scale,
                        mask[:1, ..., -width:],
                    )
                    output = mx.concatenate([row, output[1:]], axis=0)
                captured.append((width, q[0], k[0, :, -live:], v[0, :, -live:], output[0]))
                return output

            # MLX-LM has no per-layer SDPA hook. Intercept just this generation
            # and restore the shared binding even when a projection fails.
            with (
                plan.use(("qmm",), observe=observe),
                patch.object(attention, "scaled_dot_product_attention", inspect),
            ):
                prompts = batch[:1] if case == "solo" else batch
                result = backend.generate(prompts, sampling=Sampling(max_tokens=16))[0]
            if not captured:
                raise RuntimeError(f"missing layer {_LAYER} decode capture")
            ((width, *arrays),) = captured
            *inputs, words = [np.asarray(output_bits(mx, a)) for a in arrays]
            return width, inputs, words, result

        _, reference, expected, solo = capture("solo")
        print(f"Relative to solo ({live} valid keys). Token positions start at 1.")
        print("case       KV width  changed words  first changed token  scores exact")
        for case in ("batch", "padded", "trimmed"):
            width, inputs, words, result = capture(case)
            if any(not np.array_equal(a, b) for a, b in zip(inputs, reference, strict=True)):
                raise RuntimeError("valid Q/K/V differ before attention")
            first = first_divergence(solo.token_ids, result.token_ids)
            token = first + 1 if first is not None else "-"
            changed = np.count_nonzero(words != expected)
            same_scores = (
                np.asarray(solo.chosen_logprobs).tobytes()
                == np.asarray(result.chosen_logprobs).tobytes()
            )
            print(f"{case:<10} {width:>8} {changed:>14} {token:>20} {same_scores!s:>13}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="mlx-community/Qwen3.5-0.8B-4bit", help="Qwen3.5-0.8B-4bit ID or path"
    )
    probe(parser.parse_args().model)
