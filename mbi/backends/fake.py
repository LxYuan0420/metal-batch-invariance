"""Deterministic stand-in.

Token ids are a pure function of the prompt text and the length. When the
batch is large enough, one token index flips. That is the batch dependence
the metrics are built to see. Nothing here uses a clock or a GPU.
"""

from __future__ import annotations

from mbi.backends.base import batch_size
from mbi.manifest import FakeManifest
from mbi.types import Completion, Sampling, TokenLogprob


class FakeBackend:
    name = "fake"

    def __init__(
        self,
        *,
        diverge_at: int | None = None,
        diverge_from_batch: int = 2,
        slot_flip: int | None = None,
    ) -> None:
        if diverge_from_batch < 2:
            raise ValueError("divergence starts at batch size 2 or more")
        self.diverge_at = diverge_at
        self.diverge_from_batch = diverge_from_batch
        self.slot_flip = slot_flip

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        batch = batch_size(prompts)
        rows = [
            _complete(prompt, sampling, flip_at=self._flip_at(batch, index))
            for index, prompt in enumerate(prompts)
        ]
        return tuple(rows)

    def close(self) -> None:
        return None

    def fake_manifest(self) -> FakeManifest:
        """Return the divergence settings required to replay this backend."""
        return FakeManifest(
            diverge_at=self.diverge_at,
            diverge_from_batch=self.diverge_from_batch,
            slot_flip=self.slot_flip,
        )

    def _flip_at(self, batch: int, index: int) -> int | None:
        if self.diverge_at is None or batch < self.diverge_from_batch:
            return None
        if self.slot_flip is not None and index != self.slot_flip:
            return None
        return self.diverge_at


def _complete(prompt: str, sampling: Sampling, *, flip_at: int | None) -> Completion:
    ids = _token_ids(prompt, sampling.max_tokens)
    if flip_at is not None and 0 <= flip_at < len(ids):
        ids[flip_at] = (ids[flip_at] + 1) % 1000
    chosen: list[float] = []
    top: list[tuple[TokenLogprob, ...]] = []
    keep = min(sampling.top_logprobs, 2)
    for step, token_id in enumerate(ids):
        logprob = -0.05 * (step + 1)
        if flip_at is not None and step == flip_at:
            logprob -= 0.5
        pair = (
            TokenLogprob(token_id, logprob),
            TokenLogprob((token_id + 17) % 1000, logprob - 1.0),
        )
        chosen.append(logprob)
        top.append(pair[:keep])
    text = " ".join(str(token) for token in ids)
    return Completion(tuple(ids), tuple(chosen), tuple(top), text)


def _token_ids(text: str, count: int) -> list[int]:
    acc = 2166136261
    for char in text:
        acc ^= ord(char)
        acc = (acc * 16777619) & 0xFFFFFFFF
    state = acc or 1
    ids: list[int] = []
    for _ in range(count):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        ids.append(state % 1000)
    return ids
