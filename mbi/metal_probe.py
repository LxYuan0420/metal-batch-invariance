"""Whether this process can run a Metal kernel.

Set MBI_REQUIRE_METAL=1 to make an unavailable GPU an error.
"""

from __future__ import annotations

import importlib
import importlib.util
import os


def metal_status() -> tuple[bool, str]:
    """Return availability and its reason, or fail when the run requires Metal."""
    available, reason = _probe()
    if not available and os.environ.get("MBI_REQUIRE_METAL") == "1":
        raise RuntimeError(f"MBI_REQUIRE_METAL=1 but Metal is unavailable: {reason}")
    return available, reason


def _probe() -> tuple[bool, str]:
    if importlib.util.find_spec("mlx") is None:
        return False, "mlx is not installed"
    mx = importlib.import_module("mlx.core")
    metal = getattr(mx, "metal", None)
    is_available = getattr(metal, "is_available", None)
    if not callable(is_available):
        return False, "mx.metal.is_available is missing"
    if not bool(is_available()):
        return False, "mx.metal.is_available() is false; this process has no Metal GPU"
    return True, "mx.metal.is_available() is true"
