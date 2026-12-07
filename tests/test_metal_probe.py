from types import SimpleNamespace

import pytest
from mbi import metal_probe


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("available", [False, True])
def test_metal_requirement(
    monkeypatch: pytest.MonkeyPatch, required: bool, available: bool
) -> None:
    monkeypatch.setenv("MBI_REQUIRE_METAL", "1" if required else "0")
    monkeypatch.setattr(metal_probe.importlib.util, "find_spec", lambda _name: object())
    mx = SimpleNamespace(metal=SimpleNamespace(is_available=lambda: available))
    monkeypatch.setattr(metal_probe.importlib, "import_module", lambda _name: mx)
    if required and not available:
        with pytest.raises(RuntimeError, match=r"MBI_REQUIRE_METAL=1.*is_available\(\) is false"):
            metal_probe.metal_status()
    else:
        assert metal_probe.metal_status()[0] is available


def test_missing_mlx_reports_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MBI_REQUIRE_METAL", raising=False)
    monkeypatch.setattr(metal_probe.importlib.util, "find_spec", lambda _name: None)
    assert metal_probe.metal_status() == (False, "mlx is not installed")
