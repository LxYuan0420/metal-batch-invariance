from __future__ import annotations

import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from mbi import invariant
from mbi.invariant import ENV_VAR, KNOWN_OPS, InvariantRegistry, env_requested


def _always(_shape: tuple[int, ...], _dtype: str, _quant: str | None) -> bool:
    return True


def test_defaults_have_no_pretend_kernels() -> None:
    reg = InvariantRegistry()
    assert reg.registered_ops() == ()
    assert reg.is_enabled() is False
    assert reg.snapshot() == (False, ())
    assert reg.get("matmul") is None
    assert reg.supports("matmul", (1, 16), "float16", None) is False
    assert KNOWN_OPS == ("qmm", "matmul", "paged_decode", "rms_norm", "softmax")
    assert invariant.registered_ops() == ()
    assert invariant.snapshot() == (False, ())


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("no", False),
        ("on", False),
        ("2", False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        (" True ", True),
        ("yes", True),
        ("YES", True),
    ],
)
def test_env_requested_parses_vllm_batch_invariant(
    raw: str | None,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapping = {} if raw is None else {ENV_VAR: raw}
    assert env_requested(mapping) is expected
    if raw is None:
        monkeypatch.delenv(ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(ENV_VAR, raw)
    assert env_requested() is expected


def test_registration_capabilities_target_constraints_and_duplicate_guards() -> None:
    class SampleClass:
        def method(self, x: int) -> int:
            return x

        @property
        def prop(self) -> Any:
            return lambda x: x

    class Slotted:
        __slots__ = ("op",)

        def __init__(self) -> None:
            self.op = lambda x: x

    reg = InvariantRegistry()
    ns = SimpleNamespace(matmul=lambda x: x, qmm=lambda x: x, constant=42)
    reg.register(
        "qmm",
        ns,
        "qmm",
        lambda x: x + 1,
        supports=lambda shape, dtype, quant: (
            len(shape) == 2 and dtype == "float16" and quant == "4bit"
        ),
    )
    reg.register("matmul", ns, "matmul", lambda x: x + 2, supports=_always)

    assert reg.registered_ops() == ("matmul", "qmm")
    entry = reg.get("qmm")
    assert entry is not None and entry.attr == "qmm"
    assert reg.supports("qmm", (16, 64), "float16", "4bit") is True
    assert reg.supports("qmm", (16, 64), "bfloat16", "4bit") is False
    assert reg.supports("qmm", (16, 64), "float16", None) is False
    assert reg.supports("missing", (16, 64), "float16", None) is False

    with pytest.raises(ValueError, match="already registered"):
        reg.register("qmm", ns, "matmul", lambda x: x, supports=_always)
    with pytest.raises(ValueError, match="already registered under 'matmul'"):
        reg.register("dense_alias", ns, "matmul", lambda x: x, supports=_always)
    with pytest.raises(ValueError, match="non-empty"):
        reg.register(" ", ns, "matmul", lambda x: x, supports=_always)
    with pytest.raises(ValueError, match="non-empty"):
        reg.register("rms_norm", ns, "", lambda x: x, supports=_always)

    not_callable: Any = 123
    with pytest.raises(TypeError, match="replacement"):
        reg.register("rms_norm", ns, "matmul", not_callable, supports=_always)
    with pytest.raises(TypeError, match="supports"):
        reg.register("rms_norm", ns, "matmul", lambda x: x, supports=not_callable)

    # Reject classes, inherited methods, properties, slotted targets, and non-callables.
    with pytest.raises(TypeError, match="not a class"):
        reg.register("cls_op", SampleClass, "method", lambda x: x, supports=_always)
    with pytest.raises(AttributeError, match="direct writable attribute"):
        reg.register("inh_op", SampleClass(), "method", lambda x: x, supports=_always)
    with pytest.raises(AttributeError, match="direct writable attribute"):
        reg.register("prop_op", SampleClass(), "prop", lambda x: x, supports=_always)
    with pytest.raises(AttributeError, match="direct writable attribute"):
        reg.register("slot_op", Slotted(), "op", lambda x: x, supports=_always)
    with pytest.raises(AttributeError, match="direct writable attribute"):
        reg.register("missing_op", ns, "nonexistent", lambda x: x, supports=_always)
    with pytest.raises(TypeError, match="must be callable"):
        reg.register("non_call", ns, "constant", lambda x: x, supports=_always)
    with pytest.raises(KeyError, match="unknown invariant op"):
        reg.unregister("nonexistent")


def test_enable_disable_idempotence_and_exact_identity_restoration() -> None:
    reg = InvariantRegistry()

    def orig_matmul(x: int) -> int:
        return x

    def inv_matmul(x: int) -> int:
        return x + 10

    def orig_softmax(x: int) -> int:
        return x

    def inv_softmax(x: int) -> int:
        return x + 20

    ns = SimpleNamespace(matmul=orig_matmul, softmax=orig_softmax)
    reg.register("softmax", ns, "softmax", inv_softmax, supports=_always)
    reg.register("matmul", ns, "matmul", inv_matmul, supports=_always)

    assert reg.disable() == ()
    assert reg.enable() == ("matmul", "softmax")
    assert reg.is_enabled() is True
    assert reg.snapshot() == (True, ("matmul", "softmax"))
    assert ns.matmul is inv_matmul
    assert ns.softmax is inv_softmax

    # Enabling twice is a no-op and must not overwrite saved originals.
    assert reg.enable() == ("matmul", "softmax")
    assert reg.disable() == ("matmul", "softmax")
    assert reg.is_enabled() is False
    assert reg.snapshot() == (False, ())
    assert ns.matmul is orig_matmul
    assert ns.softmax is orig_softmax
    assert reg.disable() == ()


def test_late_registration_and_unregister_while_active() -> None:
    reg = InvariantRegistry()

    def orig_a() -> str:
        return "a"

    def orig_b() -> str:
        return "b"

    ns = SimpleNamespace(a=orig_a, b=orig_b)
    reg.register("qmm", ns, "a", lambda: "inv_a", supports=_always)
    reg.enable()
    assert reg.snapshot() == (True, ("qmm",))

    reg.register("paged_decode", ns, "b", lambda: "inv_b", supports=_always)
    assert reg.snapshot() == (True, ("paged_decode", "qmm"))
    assert ns.b() == "inv_b"

    removed = reg.unregister("paged_decode")
    assert removed.name == "paged_decode"
    assert ns.b is orig_b
    assert reg.snapshot() == (True, ("qmm",))

    reg.disable()
    assert ns.a is orig_a
    reg.unregister("qmm")
    assert reg.registered_ops() == ()


def test_partial_activation_failure_and_rollback_preserve_failed_bindings() -> None:
    class ReadOnlyNamespace:
        def __init__(self) -> None:
            object.__setattr__(self, "op", lambda: "ro")

        def __setattr__(self, name: str, value: object) -> None:
            raise TypeError("read-only target")

    def orig_ok() -> str:
        return "ok"

    ns = SimpleNamespace(ok=orig_ok)
    ro = ReadOnlyNamespace()
    reg = InvariantRegistry()
    reg.register("a_ok", ns, "ok", lambda: "patched", supports=_always)
    reg.register("b_ro", ro, "op", lambda: "patched", supports=_always)

    with pytest.raises(TypeError, match="read-only"):
        reg.enable()
    assert reg.is_enabled() is False
    assert reg.snapshot() == (False, ())
    assert ns.ok is orig_ok

    with pytest.raises(TypeError, match="read-only"), reg.use_invariant():
        pytest.fail("should not enter scope after failed activation")
    assert reg.is_enabled() is False
    assert ns.ok is orig_ok

    # Late registration failure while enabled leaves registry and active ops untouched.
    reg.unregister("b_ro")
    reg.enable()
    assert ns.ok() == "patched"
    with pytest.raises(TypeError, match="read-only"):
        reg.register("b_ro", ro, "op", lambda: "patched", supports=_always)
    assert reg.snapshot() == (True, ("a_ok",))
    assert reg.get("b_ro") is None
    reg.disable()
    assert ns.ok is orig_ok


def test_failed_restore_retains_binding_for_retry_and_keeps_snapshot_accurate() -> None:
    class TransientRestoreFailure:
        op: Callable[[], str]

        def __init__(self) -> None:
            object.__setattr__(self, "fail_next_restore", True)
            object.__setattr__(self, "op", lambda: "orig_flaky")

        def __setattr__(self, name: str, value: Any) -> None:
            if (
                name == "op"
                and value() == "orig_flaky"
                and object.__getattribute__(self, "fail_next_restore")
            ):
                object.__setattr__(self, "fail_next_restore", False)
                raise RuntimeError("transient restore failure")
            object.__setattr__(self, name, value)

    def orig_a() -> str:
        return "orig_a"

    ns = SimpleNamespace(a=orig_a)
    flaky = TransientRestoreFailure()
    orig_flaky = flaky.op
    reg = InvariantRegistry()
    reg.register("a_first", ns, "a", lambda: "inv_a", supports=_always)
    reg.register("b_flaky", flaky, "op", lambda: "inv_b", supports=_always)
    reg.enable()

    # First disable restores a_first, fails on b_flaky, and retains b_flaky in snapshot.
    with pytest.raises(RuntimeError, match="transient restore failure"):
        reg.disable()
    assert ns.a is orig_a
    assert flaky.op() == "inv_b"
    assert reg.is_enabled() is True
    assert reg.snapshot() == (True, ("b_flaky",))

    # Subsequent enable() / use_invariant() reapplies missing a_first without dropping b_flaky.
    with reg.use_invariant() as active:
        assert active == ("a_first", "b_flaky")
        assert ns.a() == "inv_a"
        assert flaky.op() == "inv_b"
    assert ns.a is orig_a
    assert flaky.op is orig_flaky
    assert reg.is_enabled() is False
    assert reg.snapshot() == (False, ())

    # Unregistering the last residual binding refreshes enabled state to False.
    object.__setattr__(flaky, "fail_next_restore", True)
    reg.enable()
    with pytest.raises(RuntimeError, match="transient restore failure"):
        reg.disable()
    assert reg.snapshot() == (True, ("b_flaky",))
    reg.unregister("b_flaky")
    assert flaky.op is orig_flaky
    assert reg.is_enabled() is False
    assert reg.snapshot() == (False, ())


def test_failed_rollback_and_multiple_restore_failures_preserve_notes() -> None:
    class Unrestorable:
        def __init__(self) -> None:
            object.__setattr__(self, "patched", False)
            object.__setattr__(self, "op", lambda: "orig")

        def __setattr__(self, name: str, value: object) -> None:
            if object.__getattribute__(self, "patched"):
                raise RuntimeError("cannot restore")
            object.__setattr__(self, "patched", True)
            object.__setattr__(self, name, value)

    class AlwaysFailSet:
        def __init__(self) -> None:
            object.__setattr__(self, "op", lambda: "ro")

        def __setattr__(self, name: str, value: object) -> None:
            raise TypeError("cannot patch")

    stuck = Unrestorable()
    broken = AlwaysFailSet()
    reg = InvariantRegistry()
    reg.register("a_stuck", stuck, "op", lambda: "inv", supports=_always)
    reg.register("b_broken", broken, "op", lambda: "inv", supports=_always)

    with pytest.raises(TypeError, match="cannot patch") as exc_info:
        reg.enable()
    notes = getattr(exc_info.value, "__notes__", [])
    assert any(
        "rollback failed for 'a_stuck'" in note and "cannot restore" in note for note in notes
    )
    assert reg.snapshot() == (True, ("a_stuck",))

    # Multiple restore failures during disable() preserve secondary failures in notes.
    stuck_two = Unrestorable()
    reg2 = InvariantRegistry()
    reg2.register("a_one", Unrestorable(), "op", lambda: "inv", supports=_always)
    reg2.register("b_two", stuck_two, "op", lambda: "inv", supports=_always)
    reg2.enable()
    with pytest.raises(RuntimeError, match="cannot restore") as disable_exc:
        reg2.disable()
    disable_notes = getattr(disable_exc.value, "__notes__", [])
    assert any("additional restore failure for 'a_one'" in note for note in disable_notes)
    assert reg2.snapshot() == (True, ("a_one", "b_two"))


def test_disable_releases_only_explicit_ownership_across_overlapping_scopes() -> None:
    def orig() -> str:
        return "orig"

    ns = SimpleNamespace(op=orig)
    reg = InvariantRegistry()
    reg.register("matmul", ns, "op", lambda: "inv", supports=_always)

    # Explicit enable + scope + explicit disable keeps scope active until exit.
    reg.enable()
    with reg.use_invariant():
        assert reg.disable() == ()
        assert reg.is_enabled() is True
        assert ns.op() == "inv"
    assert reg.is_enabled() is False
    assert ns.op is orig

    # Concurrent threads: Thread 2's disable() does not break Thread 1's scope or Thread 3's lease.
    t1_in = threading.Event()
    disable_done = threading.Event()
    t3_in = threading.Event()
    t1_done = threading.Event()
    observed: list[bool] = []

    def thread_one() -> None:
        with reg.use_invariant():
            t1_in.set()
            assert disable_done.wait(timeout=5)
            observed.append(reg.is_enabled() and ns.op() == "inv")
            assert t3_in.wait(timeout=5)
        t1_done.set()

    def thread_two() -> None:
        assert t1_in.wait(timeout=5)
        assert reg.disable() == ()
        disable_done.set()

    def thread_three() -> None:
        assert disable_done.wait(timeout=5)
        with reg.use_invariant():
            t3_in.set()
            assert t1_done.wait(timeout=5)
            observed.append(reg.is_enabled() and ns.op() == "inv")

    threads = [
        threading.Thread(target=thread_one),
        threading.Thread(target=thread_two),
        threading.Thread(target=thread_three),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert observed == [True, True]
    assert reg.snapshot() == (False, ())
    assert ns.op is orig


def test_nested_scopes_and_exception_rollback() -> None:
    def orig() -> str:
        return "orig"

    ns = SimpleNamespace(op=orig)
    reg = InvariantRegistry()
    reg.register("matmul", ns, "op", lambda: "inv", supports=_always)

    with reg.use_invariant() as outer_ops:
        assert outer_ops == ("matmul",)
        assert ns.op() == "inv"
        with pytest.raises(ValueError, match="boom"), reg.use_invariant():
            assert reg.is_enabled() is True
            raise ValueError("boom")
        assert reg.is_enabled() is True
        assert ns.op() == "inv"

    assert reg.is_enabled() is False
    assert ns.op is orig


def test_process_wide_module_facade_and_init_from_env() -> None:
    def orig() -> str:
        return "orig"

    ns = SimpleNamespace(op=orig)
    invariant.register("rms_norm", ns, "op", lambda: "inv", supports=_always)
    try:
        assert invariant.registered_ops() == ("rms_norm",)
        assert invariant.get("rms_norm") is not None
        assert invariant.supports("rms_norm", (4, 64), "float32", None) is True
        assert invariant.init_batch_invariance({ENV_VAR: "0"}) == (False, ())
        assert invariant.is_enabled() is False
        assert invariant.init_batch_invariance({ENV_VAR: "yes"}) == (True, ("rms_norm",))
        assert invariant.is_enabled() is True
        assert ns.op() == "inv"
        invariant.disable()
        assert ns.op is orig
        with invariant.use_invariant() as active:
            assert active == ("rms_norm",)
            assert invariant.snapshot() == (True, ("rms_norm",))
        assert invariant.snapshot() == (False, ())
    finally:
        invariant.disable()
        invariant.unregister("rms_norm")
    assert invariant.registered_ops() == ()
