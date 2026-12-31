"""Train a two-action policy on frozen Qwen2 scores and check its sampling ratios."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import tomllib
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from importlib import import_module, metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from examples.rl.report import DIGITS, report
from mbi.invariant.ops import ProjectionPlan
from mbi.metal_probe import metal_status
from mbi.rl.forward import teacher_scores

_ZERO = ord("0")
_ACTIONS = 2
_ADVANTAGE_FLOOR = 1e-5  # An all-equal group has zero advantage.


@dataclass(frozen=True)
class Config:
    seed: int
    steps: int
    group_size: int
    learning_rate: float

    def __post_init__(self) -> None:
        if any(type(x) is not int for x in (self.seed, self.steps, self.group_size)):
            raise ValueError("seed, steps and group_size must be integers")
        if not 0 <= self.seed < 2**32 or self.steps < 1 or self.group_size < 2:
            raise ValueError("use a uint32 seed, steps >= 1 and group_size >= 2")
        if type(self.learning_rate) not in (int, float) or not 0 < self.learning_rate < math.inf:
            raise ValueError("learning_rate must be finite and positive")


@contextmanager
def seeded_qwen(seed: int) -> Generator[Any]:
    """Build a local two-layer model and isolate model and sampling randomness."""
    mx = import_module("mlx.core")
    qwen = import_module("mlx_lm.models.qwen2")
    args = qwen.ModelArgs(
        model_type="qwen2",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        rms_norm_eps=1e-6,
        vocab_size=128,
        tie_word_embeddings=True,
    )
    high, low = mx.random.state[0].tolist()
    try:
        mx.random.seed(seed)
        yield qwen.Model(args)
    finally:
        mx.random.seed((high << 32) | low)


def _logprobs(logits: Any) -> Any:
    """Use the same normalization as MLX-LM's BatchGenerator."""
    mx = import_module("mlx.core")
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def _policy_logits(weights: Any, scores: Any) -> Any:
    """Only ASCII 0 and 1 are valid answers. Preserve the engine's vocabulary layout."""
    mx = import_module("mlx.core")
    features = scores.astype(mx.float32)
    logits = (features - features.mean(axis=-1, keepdims=True)) @ weights
    padding = (_ZERO, features.shape[1] - _ZERO - _ACTIONS)
    return mx.pad(logits, [(0, 0), padding], constant_values=-mx.inf)


def _sample(model: Any, weights: Any, prompt: list[int], count: int) -> tuple[Any, Any]:
    """Generate independent single-token responses at the solo batch shape."""
    mx = import_module("mlx.core")
    generator = import_module("mlx_lm.generate").BatchGenerator

    def process(context: Any, logits: Any) -> Any:
        return _policy_logits(weights, _logprobs(logits))

    with closing(
        generator(
            model,
            logits_processors=[process],
            sampler=mx.random.categorical,
            max_tokens=1,
            prefill_batch_size=1,
            completion_batch_size=1,
        )
    ) as engine:
        engine.insert([prompt.copy() for _ in range(count)])
        rows = []
        while responses := engine.next_generated():
            rows.extend(responses)
    if len(rows) != count:
        raise RuntimeError(f"expected {count} one-token responses, got {len(rows)}")
    actions = mx.array([row.token - _ZERO for row in rows])
    chosen = mx.stack([row.logprobs[row.token] for row in rows])
    return actions, chosen


def _loss(
    weights: Any, scores: Any, actions: Any, sampled: Any, advantages: Any
) -> tuple[Any, Any]:
    """Return the exact chosen scores used by the group-relative policy gradient."""
    mx = import_module("mlx.core")
    chosen = _logprobs(_policy_logits(weights, scores))[0, _ZERO + actions]
    return -mx.mean(advantages * mx.exp(chosen - sampled)), chosen


def train(config: Config) -> dict[str, Any]:
    """Measure both scoring paths on each group before updating the shared policy."""
    mx = import_module("mlx.core")
    nn = import_module("mlx.nn")
    rng = random.Random(config.seed)
    gradient = mx.value_and_grad(_loss)
    history = []
    with seeded_qwen(config.seed) as model:
        model.set_dtype(mx.float16)
        nn.quantize(model, group_size=64, bits=4)
        model.freeze()
        model.eval()
        mx.eval(model.parameters())
        plan = ProjectionPlan(model)
        weights = mx.zeros((model.args.vocab_size, _ACTIONS))
        for step in range(config.steps):
            if step % len(DIGITS) == 0:
                order = rng.sample(DIGITS, len(DIGITS))
            digit = order[step % len(DIGITS)]
            prompt = list(f"Is this digit odd? {digit}".encode("ascii"))
            actions, sampled = _sample(model, weights, prompt, config.group_size)
            reward = (actions == digit % 2).astype(mx.float32)
            advantages = (reward - reward.mean()) / mx.maximum(mx.std(reward), _ADVANTAGE_FLOOR)

            # All actions share the same first-token distribution. They are
            # independent answers, never a continuation of each other.
            emitted = [_ZERO + actions[0].item()]
            stock = teacher_scores(model, plan, prompt, emitted, projection=False, attention=False)
            matched = teacher_scores(model, plan, prompt, emitted)
            args = actions, sampled, advantages
            (_, off), _ = gradient(weights, stock, *args)
            (_, on), update = gradient(weights, matched, *args)
            history.append(
                {
                    "step": step + 1,
                    "digit": digit,
                    "actions": actions.tolist(),
                    "sampler": sampled.tolist(),
                    "stock": off.tolist(),
                    "matched": on.tolist(),
                }
            )
            weights = weights - config.learning_rate * update
            mx.eval(weights)
    return {
        "config": asdict(config),
        "device": mx.device_info()["device_name"],
        "versions": {name: metadata.version(name) for name in ("mlx", "mlx-lm")},
        "steps": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--out", type=Path, default=Path("runs/rl"))
    args = parser.parse_args()
    try:
        config = Config(**tomllib.loads(args.config.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(f"{args.config}: {exc}")
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"--out must be a directory: {args.out}")
    for name in ("training.json.gz", "steps.csv", "training.svg"):
        path = args.out / name
        if path.is_dir() or path.resolve() == args.config.resolve():
            parser.error(f"cannot write training output to {path}")
    available, reason = metal_status()
    if not available:
        parser.error(f"run on Apple Silicon with the metal extra ({reason})")
    run = train(config)
    result = report(run)
    raw = gzip.compress(json.dumps(run, allow_nan=False).encode(), mtime=0)
    args.out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        staged = Path(tmp)
        (staged / "training.json.gz").write_bytes(raw)
        (staged / "steps.csv").write_text(result.csv, encoding="utf-8")
        (staged / "training.svg").write_text(result.chart, encoding="utf-8")
        for path in staged.iterdir():
            path.replace(args.out / path.name)
    print(result.summary)
    print(f"Open {args.out / 'training.svg'} for the reward and ratio curves.")
    if not result.exact:
        raise SystemExit("The matched trainer diverged. Inspect steps.csv for the affected steps.")


if __name__ == "__main__":
    main()
