"""Whether this process can run a Metal kernel.

GitHub's macos-15 runners are virtualized Apple M1 machines. MLX may import
there while `mx.metal.is_available()` is false. Callers skip GPU work in that
case instead of treating it as a test failure.
"""

from __future__ import annotations

import importlib
import importlib.util


def metal_status() -> tuple[bool, str]:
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
