"""Process-wide registry and context manager for batch-invariant operators.

Real kernels and plugins register reversible attribute patches on modules or
namespaces here. Importing this module installs no fake kernels and mutates no
third-party modules.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

ENV_VAR = "VLLM_BATCH_INVARIANT"
KNOWN_OPS: tuple[str, ...] = ("qmm", "matmul", "paged_decode", "rms_norm", "softmax")
_TRUTHY_ENV = frozenset({"1", "true", "yes"})

SupportsFn = Callable[[tuple[int, ...], str, str | None], bool]


@dataclass(frozen=True)
class OpReplacement:
    """Named reversible patch for one operator and its capability predicate."""

    name: str
    target: object
    attr: str
    replacement: Callable[..., Any]
    supports: SupportsFn


@dataclass(frozen=True)
class _SavedBinding:
    entry: OpReplacement
    original: Callable[..., Any]


def env_requested(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether ``VLLM_BATCH_INVARIANT`` asks for invariant mode (1/true/yes)."""
    source = os.environ if environ is None else environ
    raw = source.get(ENV_VAR)
    if raw is None:
        return False
    return raw.strip().lower() in _TRUTHY_ENV


class InvariantRegistry:
    """Thread-safe registry of named, reversible operator replacements."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, OpReplacement] = {}
        self._targets: dict[tuple[int, str], str] = {}
        self._saved: dict[str, _SavedBinding] = {}
        self._explicit_enabled = False
        self._scope_depth = 0

    def register(
        self,
        name: str,
        target: object,
        attr: str,
        replacement: Callable[..., Any],
        *,
        supports: SupportsFn,
    ) -> OpReplacement:
        """Register one named replacement on a module or namespace and activate if enabled."""
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("invariant op name must be a non-empty stripped string")
        if not isinstance(attr, str) or not attr.strip() or attr != attr.strip():
            raise ValueError("target attribute name must be a non-empty stripped string")
        if not callable(replacement):
            raise TypeError("replacement must be callable")
        if not callable(supports):
            raise TypeError("supports must be callable")
        _validate_direct_callable_target(target, attr)

        entry = OpReplacement(
            name=name,
            target=target,
            attr=attr,
            replacement=replacement,
            supports=supports,
        )
        target_key = (id(target), attr)
        with self._lock:
            if name in self._entries:
                raise ValueError(f"invariant op {name!r} is already registered")
            if target_key in self._targets:
                owner = self._targets[target_key]
                raise ValueError(f"target attribute {attr!r} is already registered under {owner!r}")
            if self._has_lease():
                # Apply the patch before committing registry state so a failed
                # setattr leaves the registry untouched.
                self._activate_entry(entry)
            self._entries[name] = entry
            self._targets[target_key] = name
            return entry

    def unregister(self, name: str) -> OpReplacement:
        """Restore an active replacement if needed and remove it from the registry."""
        with self._lock:
            entry = self._entries.get(name)
            if entry is None:
                raise KeyError(f"unknown invariant op {name!r}")
            if name in self._saved:
                self._restore_entry(name)
            del self._entries[name]
            del self._targets[(id(entry.target), entry.attr)]
            return entry

    def registered_ops(self) -> tuple[str, ...]:
        """Return sorted names of all registered replacements."""
        with self._lock:
            return tuple(sorted(self._entries))

    def get(self, name: str) -> OpReplacement | None:
        """Look up a registered replacement by name."""
        with self._lock:
            return self._entries.get(name)

    def supports(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: str,
        quant: str | None = None,
    ) -> bool:
        """Query whether a registered replacement supports ``(shape, dtype, quant)``."""
        with self._lock:
            entry = self._entries.get(name)
        if entry is None:
            return False
        return bool(entry.supports(shape, dtype, quant))

    def is_enabled(self) -> bool:
        """Return whether invariant mode is leased or has residual active bindings."""
        with self._lock:
            return self._has_lease() or bool(self._saved)

    def snapshot(self) -> tuple[bool, tuple[str, ...]]:
        """Return ``(enabled, sorted_active_op_names)`` atomically."""
        with self._lock:
            return self._has_lease() or bool(self._saved), tuple(sorted(self._saved))

    def enable(self) -> tuple[str, ...]:
        """Enable invariant mode idempotently, activating any unpatched registered ops."""
        with self._lock:
            self._activate_missing()
            self._explicit_enabled = True
            return tuple(sorted(self._saved))

    def disable(self) -> tuple[str, ...]:
        """Release explicit ownership; restore originals once no scope remains active."""
        with self._lock:
            self._explicit_enabled = False
            if self._scope_depth > 0 or not self._saved:
                return ()
            return self._deactivate_all()

    @contextmanager
    def use_invariant(self) -> Generator[tuple[str, ...], None, None]:
        """Enable invariant mode for a dynamic scope, supporting nesting and concurrency."""
        with self._lock:
            self._activate_missing()
            self._scope_depth += 1
            active = tuple(sorted(self._saved))
        try:
            yield active
        finally:
            with self._lock:
                self._scope_depth -= 1
                if self._scope_depth == 0 and not self._explicit_enabled and self._saved:
                    self._deactivate_all()

    def init_batch_invariance(
        self,
        environ: Mapping[str, str] | None = None,
    ) -> tuple[bool, tuple[str, ...]]:
        """Enable invariant mode when ``VLLM_BATCH_INVARIANT`` is truthy and return snapshot."""
        with self._lock:
            if env_requested(environ):
                self.enable()
            return self.snapshot()

    def _has_lease(self) -> bool:
        return self._explicit_enabled or self._scope_depth > 0

    def _activate_missing(self) -> None:
        activated: list[str] = []
        try:
            for name in sorted(self._entries):
                if name in self._saved:
                    continue
                self._activate_entry(self._entries[name])
                activated.append(name)
        except BaseException as exc:
            self._rollback_names(activated, exc)
            raise

    def _activate_entry(self, entry: OpReplacement) -> None:
        original = _validate_direct_callable_target(entry.target, entry.attr)
        setattr(entry.target, entry.attr, entry.replacement)
        self._saved[entry.name] = _SavedBinding(entry=entry, original=original)

    def _deactivate_all(self) -> tuple[str, ...]:
        restored: list[str] = []
        first_error: BaseException | None = None
        for name in reversed(list(self._saved)):
            try:
                self._restore_entry(name)
                restored.append(name)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                else:
                    first_error.add_note(f"additional restore failure for {name!r}: {exc!r}")
        if first_error is not None:
            raise first_error
        return tuple(sorted(restored))

    def _restore_entry(self, name: str) -> None:
        saved = self._saved[name]
        setattr(saved.entry.target, saved.entry.attr, saved.original)
        del self._saved[name]

    def _rollback_names(self, names: list[str], primary: BaseException) -> None:
        for name in reversed(names):
            if name not in self._saved:
                continue
            try:
                self._restore_entry(name)
            except BaseException as rollback_exc:
                primary.add_note(f"rollback failed for {name!r}: {rollback_exc!r}")


def _validate_direct_callable_target(target: object, attr: str) -> Callable[..., Any]:
    if isinstance(target, type):
        raise TypeError("target must be a module or namespace instance, not a class")
    target_dict = getattr(target, "__dict__", None)
    if not isinstance(target_dict, dict) or attr not in target_dict:
        raise AttributeError(f"{target!r} has no direct writable attribute {attr!r}")
    current = target_dict[attr]
    if not callable(current):
        raise TypeError(f"target attribute {attr!r} must be callable")
    return current


_REGISTRY = InvariantRegistry()

register = _REGISTRY.register
unregister = _REGISTRY.unregister
registered_ops = _REGISTRY.registered_ops
get = _REGISTRY.get
supports = _REGISTRY.supports
enable = _REGISTRY.enable
disable = _REGISTRY.disable
is_enabled = _REGISTRY.is_enabled
snapshot = _REGISTRY.snapshot
use_invariant = _REGISTRY.use_invariant
init_batch_invariance = _REGISTRY.init_batch_invariance

__all__ = [
    "ENV_VAR",
    "KNOWN_OPS",
    "InvariantRegistry",
    "OpReplacement",
    "SupportsFn",
    "disable",
    "enable",
    "env_requested",
    "get",
    "init_batch_invariance",
    "is_enabled",
    "register",
    "registered_ops",
    "snapshot",
    "supports",
    "unregister",
    "use_invariant",
]
