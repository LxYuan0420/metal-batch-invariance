from mbi.microbench.mlx_eval import _quantize


class _FakeMx:
    def __init__(self, packed: object) -> None:
        self.packed = packed

    def quantize(
        self,
        weight: object,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
    ) -> object:
        assert weight == "W"
        assert group_size == 64
        assert bits == 4
        assert mode == "affine"
        return self.packed


def test_quantize_accepts_a_list_or_a_tuple() -> None:
    assert _quantize(_FakeMx(["wq", "scales", "biases"]), "W") == ("wq", "scales", "biases")
    assert _quantize(_FakeMx(("wq", "scales")), "W") == ("wq", "scales", None)


def test_quantize_rejects_a_non_sequence() -> None:
    try:
        _quantize(_FakeMx("not-packed"), "W")
    except RuntimeError as exc:
        assert "got str" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")
