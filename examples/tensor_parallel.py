"""Separate local projection drift from MLX ring reduction drift on a seeded Qwen2."""

from __future__ import annotations

import hashlib
from importlib import import_module
from typing import Any

import numpy as np
from mbi.invariant.ops import ProjectionPlan
from mbi.kernels.metal_ops import locked_matmul
from mbi.microbench.collectives import SHARDS, fixed_sum, pairwise, require_all, ring


def project_rows(mx: Any, x: Any, weight: Any, parts: int) -> Any:
    """Round every logical dot product before combining adjacent partials."""
    rows = x.reshape(-1, x.shape[-1])
    if parts == 1:
        return locked_matmul(rows, weight.T)
    xs = mx.split(rows, parts, axis=1)
    ws = mx.split(weight, parts, axis=1)
    return pairwise(mx.stack([locked_matmul(a, b.T) for a, b in zip(xs, ws, strict=True)]))


def main() -> None:
    mx = import_module("mlx.core")
    group = ring(mx)
    nn = import_module("mlx.nn")
    distributed = import_module("mlx.nn.layers.distributed")
    qwen = import_module("mlx_lm.models.qwen2")
    # Four KV heads let each supported rank own at least one head.
    mx.random.seed(255)
    args = qwen.ModelArgs(
        model_type="qwen2",
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=512,
        rms_norm_eps=1e-6,
        vocab_size=128,
    )
    model = qwen.Model(args)
    model.set_dtype(mx.float16)
    model.eval()
    tokens = mx.random.randint(0, args.vocab_size, (32, 5), key=mx.random.key(255))
    stock = model(tokens)
    with ProjectionPlan(model).use(("matmul",)):
        locked = model(tokens)
    mx.eval(stock, locked)
    # At one rank this still identifies the two projections that split K.
    model.shard(group)

    def check(name: str, reference: Any, *, enforce: bool = False) -> Any:
        # Materialize on all ranks, including ranks that do not print the report.
        batch = model(tokens)
        mx.eval(batch)
        solo = []
        for row in tokens:
            logits = model(row[None])
            mx.eval(logits)
            solo.append(logits)
        peers = mx.distributed.all_gather(batch, group=group).reshape(group.size(), *batch.shape)
        mx.eval(peers)
        individual = mx.concatenate(solo)
        finite = all(mx.all(mx.isfinite(x)).item() for x in (peers, individual, reference))
        require_all(mx, group, finite, "non-finite Qwen2 logits")
        words = batch.view(mx.uint16)
        drift = mx.sum(words != individual.view(mx.uint16)).item()
        unsharded = mx.sum(words != reference.view(mx.uint16)).item()
        disagreement = mx.sum(words != peers.view(mx.uint16)).item()
        if group.rank() == 0:
            print(
                f"{group.size()} ranks {name}  changed words vs solo {drift}/{words.size}, "
                f"vs unsharded {unsharded}, across ranks {disagreement}"
            )
        if enforce:
            require_all(mx, group, drift + disagreement == 0, f"{name} logits differed")
        return words

    check("native", stock)
    plan = ProjectionPlan(model)

    class LocalProjection(nn.Module):
        """Use a fixed dot product on each shard. Only row-parallel layers sum results."""

        def __init__(self, layer: Any, ordered: bool, parts: int) -> None:
            super().__init__()
            self.layer = layer
            self.ordered = ordered
            self.reduce = isinstance(layer, distributed.ShardedToAllLinear)
            self.parts = parts if self.reduce else 1

        def __call__(self, x: Any) -> Any:
            layer = self.layer
            y = project_rows(mx, x, layer.weight, self.parts)
            y = y.reshape(*x.shape[:-1], -1)
            if self.reduce:
                y = (
                    fixed_sum(mx, group, y)
                    if self.ordered
                    else mx.distributed.all_sum(y, group=group)
                )
            return y + layer.bias if "bias" in layer else y

    # Keep the model's native weight sharding. Only this disposable model is modified.
    modules = dict(model.named_modules())
    shards = {
        name: layer
        for name, layer in modules.items()
        if type(layer) in (distributed.AllToShardedLinear, distributed.ShardedToAllLinear)
    }
    if not any(isinstance(layer, distributed.ShardedToAllLinear) for layer in shards.values()):
        raise RuntimeError("no row-parallel Qwen2 projections found")
    for name, ordered, parts in (
        ("fixed projections", False, 1),
        ("fixed projections + tree", True, 1),
        ("fixed K boundaries + tree", True, SHARDS // group.size()),
    ):
        for path, layer in shards.items():
            owner, _, key = path.rpartition(".")
            modules[owner][key] = LocalProjection(layer, ordered, parts)
        with plan.use(("matmul",)):
            words = check(name, locked, enforce=ordered)
            plan.check_generation()
    digest = hashlib.sha256(np.asarray(words).tobytes()).hexdigest()
    print(f"Qwen2 logits {group.size()} {group.rank()} {digest}", flush=True)


if __name__ == "__main__":
    main()
