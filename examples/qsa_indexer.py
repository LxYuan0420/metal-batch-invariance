"""Compare the trained Qwen4 indexer's selected groups on seeded hidden states."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from mbi.backends.mlx_unpad import SoloQMM
from mbi.microbench.qsa import BLOCK, END, GROUP, KV_HEADS, SEED, TOPK, WIDTH

# The target starts decode beyond the 512-group budget. Short requests fit one page.
_PREFIX, _SHORT, _STEPS = END - 1, 64, 64
_BATCH, _HIDDEN, _SEEDS = 32, 2048, 4
_INDEX_HEADS, _INDEX_WIDTH = 4, 128
_SHARD = "model-00003-of-00007.safetensors"
_LAYER = "layers.3.self_attn"


def _attention(mx: Any, model: Path) -> Any:
    """Read just five tensors from the MLX-LM affine 4-bit text checkpoint."""
    nn = import_module("mlx.nn")
    language = import_module("mlx_vlm.models.qwen4_exp.language")
    config = json.loads((model / "config.json").read_text())
    args = language.TextConfig.from_dict(config["text_config"])
    if (
        args.hidden_size,
        args.indexer_n_heads,
        args.indexer_head_dim,
        args.indexer_compress_ratio,
        args.indexer_budget,
    ) != (_HIDDEN, _INDEX_HEADS, _INDEX_WIDTH, GROUP, TOPK * GROUP) or config["quantization"] != {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
    }:
        raise ValueError("expected the Qwen4-35B-A3B-4bit-text configuration")
    attention = language.Qwen4ExpAttention(args)
    indexer = attention.indexer
    channels = (_INDEX_HEADS + 1) * _INDEX_WIDTH
    indexer.index_qk_proj = nn.QuantizedLinear(
        _HIDDEN, channels, bias=False, **config["quantization"]
    )
    # MLX-LM exports fold the unit offset into the RMSNorm scales.
    indexer.q_layernorm = nn.RMSNorm(_INDEX_WIDTH, eps=args.rms_norm_eps)
    indexer.k_layernorm = nn.RMSNorm(_INDEX_WIDTH, eps=args.rms_norm_eps)
    reader = import_module("safetensors").safe_open
    with reader(str(model / _SHARD), framework="pt") as shard:
        for name in ("index_qk_proj", "q_layernorm", "k_layernorm"):
            layer = indexer[name]
            weights = []
            for key in layer.parameters():
                path = f"model.{_LAYER}.indexer.{name}.{key}"
                if list(layer[key].shape) != shard.get_slice(path).get_shape():
                    raise ValueError(f"unexpected shape for {path}")
                tensor = mx.array(shard.get_tensor(path))
                dtype = mx.uint32 if layer[key].dtype == mx.uint32 else mx.bfloat16
                if tensor.dtype != dtype:
                    raise ValueError(f"unexpected dtype for {path}")
                weights.append((key, tensor))
            layer.load_weights(weights)
    return attention


def _cache(fixture: Any, attention: Any, geometry: Any, pages: int) -> Any:
    """Allocate one layer of real index pages with the engine's QSA test utilities."""
    spec = fixture.QSAAttentionSpec(
        block_size=BLOCK,
        num_kv_heads=KV_HEADS,
        head_size=WIDTH,
        dtype=fixture.torch.bfloat16,
        compress_ratio=GROUP,
        index_head_dim=_INDEX_WIDTH,
    )
    engine = fixture.VllmConfig()
    fixture.record_kv_cache_layout(engine.cache_config, fixture.KV_CACHE_LAYOUT)
    group = fixture.KVCacheGroup.from_layers(
        {_LAYER: fixture.FullAttentionManager.layer_config(spec)}
    )
    config = fixture.get_kv_cache_config_from_groups(engine, [group], num_blocks=pages)
    config.kv_cache_layout = engine.cache_config.kv_cache_layout
    cache = fixture.QSAIndexerCache.from_upstream(fixture.KVCacheStorage(config), [_LAYER])
    return fixture.PagedQSAIndexer(attention, cache, 0, geometry)


@dataclass(frozen=True)
class Replay:
    prefill: np.ndarray
    projections: np.ndarray
    groups: np.ndarray


def _replay(fixture: Any, attention: Any, target: Any, neighbors: Any, *, isolate: bool) -> Replay:
    """Vary only the decode projection width. Use a fresh cache for each trajectory."""
    mx = fixture.mx
    geometry = import_module("vllm_metal.attention.runtime.hybrid_plan").QSAIndexerGeometry(
        _INDEX_HEADS, _INDEX_WIDTH, GROUP, TOPK * GROUP
    )
    count = len(neighbors)
    # Three disjoint target pages and one per short request.
    tables = mx.array([[2, 0, 1]] + [[3 + i, 0, 0] for i in range(count)], mx.int32)
    indexer = _cache(fixture, attention, geometry, 3 + count)
    project = attention.indexer.index_qk_proj
    control = SoloQMM() if isolate else None
    offsets = range(count + 2)  # One token per request during decode.

    def select(qk: Any, starts: list[int], lengths: list[int]) -> Any:
        ctx = fixture.PagedAttentionContext(
            slot_mapping=[],
            context_lens=lengths,
            offsets=starts,
            cu_seqlens=[0, *np.cumsum(np.subtract(lengths, starts)).tolist()],
        )
        plan = fixture.QSAStepPlan.for_context(ctx, geometry, 1)
        if not plan.score_batches:
            raise ValueError("the target never entered sparse selection")
        indexer.update(qk, plan, tables, BLOCK)
        return indexer.select(qk, plan, tables, BLOCK)

    # Both packed runs begin with the same isolated target history.
    prefix = project(target[None, :_PREFIX])[0]
    if count:
        other = project(neighbors[:, :_SHORT].reshape(1, -1, _HIDDEN))[0]
        prefix = mx.concatenate([prefix, other])
    lengths = [_PREFIX] + [_SHORT] * count
    prefill = np.asarray(select(prefix, [0] * len(lengths), lengths)[:_PREFIX])
    words, groups = [], []
    for i in range(_STEPS):
        row = target[_PREFIX + i : _PREFIX + i + 1]
        x = mx.concatenate([row, neighbors[:, _SHORT + i]])
        qk = (control.packed(project, x[None], offsets) if control else project(x[None]))[0]
        starts = lengths
        lengths = [n + 1 for n in starts]
        chosen = select(qk, starts, lengths)
        mx.eval(chosen)
        words.append(qk[0].view(mx.uint16))
        groups.append(chosen[0])
    return Replay(
        prefill, np.asarray(mx.stack(words)), _checked_groups(np.asarray(mx.stack(groups)))
    )


def _checked_groups(groups: np.ndarray) -> np.ndarray:
    """Every target step must pick TOPK distinct complete groups in ascending order."""
    complete = (END + np.arange(_STEPS)) // GROUP
    if (
        groups.shape != (_STEPS, TOPK)
        or groups.dtype != np.int32
        or np.any(groups[:, 0] < 0)
        or np.any(groups[:, -1] >= complete)
        or np.any(np.diff(groups, axis=1) <= 0)
    ):
        raise ValueError("incomplete or invalid target selection")
    return groups


def _compare(label: str, solo: Replay, other: Replay) -> bool:
    """Check all selected IDs, including the first replacement in the group set."""
    if not np.array_equal(solo.prefill, other.prefill):
        raise ValueError("target group selections already differed during prefill")
    changed = np.flatnonzero(np.any(solo.groups != other.groups, axis=1))
    projections = np.count_nonzero(np.any(solo.projections != other.projections, axis=1))
    print(
        f"{label}   changed projections {projections}/{_STEPS}"
        f"   changed groups {len(changed)}/{_STEPS}"
    )
    if changed.size:
        step = changed[0]
        before, after = solo.groups[step], other.groups[step]
        lost = np.setdiff1d(before, after).tolist()
        gained = np.setdiff1d(after, before).tolist()
        print(f"  step {step}   lost {lost}   gained {gained}")
    return not (changed.size or projections)


def _inputs(mx: Any, seed: int) -> tuple[Any, Any]:
    """Use identical seeded hidden states for every replay, without token feedback."""
    rng = np.random.default_rng(seed)

    def hidden(*shape: int) -> Any:
        return mx.array(rng.standard_normal((*shape, _HIDDEN), dtype=np.float32), mx.bfloat16)

    return hidden(_PREFIX + _STEPS), hidden(_BATCH - 1, _SHORT + _STEPS)


def main() -> int:
    """Report packed drift and require exact agreement for the projection control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Qwen4-35B-A3B-4bit-text directory"
    )
    parser.add_argument("--require-invariant", action="store_true", help="fail on packed drift too")
    args = parser.parse_args()
    for name in ("config.json", _SHARD):
        if not (args.model / name).is_file():
            parser.error(f"expected {name} in {args.model}")
    try:
        fixture = import_module("tests.attention.test_qwen4_qsa")
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}. Put the vLLM-Metal checkout and its test dependencies on PYTHONPATH.")
    if not fixture.mx.metal.is_available() or fixture.mx.default_device() != fixture.mx.gpu:
        parser.error("the indexer check requires Metal as the default device")
    attention = _attention(fixture.mx, args.model)
    passed = True
    for seed in range(SEED, SEED + _SEEDS):
        target, others = _inputs(fixture.mx, seed)
        solo = _replay(fixture, attention, target, others[:0], isolate=False)
        print(f"Seed {seed}")
        packed = _compare(
            "Packed", solo, _replay(fixture, attention, target, others, isolate=False)
        )
        control = _compare(
            "solo_qmm", solo, _replay(fixture, attention, target, others, isolate=True)
        )
        passed &= control and (packed or not args.require_invariant)
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
