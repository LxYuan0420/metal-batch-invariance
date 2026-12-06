from mbi.metal_probe import metal_status


def test_linux_has_no_metal_gpu() -> None:
    available, reason = metal_status()
    assert available is False
    assert "mlx is not installed" in reason
