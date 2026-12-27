import pytest
from mbi.hooks import find_layers, hidden_vector, pad_tokens, trace_layers


class Add:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, hidden: list[float]) -> list[float]:
        return [item + self.value for item in hidden]


def test_trace_restores_layers_and_keeps_outputs() -> None:
    layers = [Add(1.0), Add(2.0)]

    def forward() -> list[float]:
        hidden = [0.0, 0.0]
        for layer in layers:
            hidden = layer(hidden)
        return hidden

    captured = trace_layers(layers, forward)
    assert captured == ((1.0, 1.0), (3.0, 3.0))
    assert layers[0]([0.0]) == [1.0]


def test_trace_restores_when_forward_raises() -> None:
    layers = [Add(1.0)]

    def forward() -> None:
        layers[0]([0.0])
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        trace_layers(layers, forward)
    assert layers[0]([0.0]) == [1.0]


def test_pad_tokens_right_pads_and_keeps_lengths() -> None:
    padded, lengths = pad_tokens([[1, 2], [3]])
    assert padded == [[1, 2], [3, 0]]
    assert lengths == (2, 1)
    with pytest.raises(ValueError):
        pad_tokens([])


def test_find_layers_walks_common_paths() -> None:
    block = object()

    class Inner:
        def __init__(self) -> None:
            self.layers = [block]

    class Model:
        def __init__(self) -> None:
            self.model = Inner()

    path, found = find_layers(Model())
    assert path == "model.layers"
    assert found == [block]
    with pytest.raises(LookupError):
        find_layers(object())


def test_hidden_vector_selects_batch_and_position() -> None:
    hidden = [
        [[1.0, 2.0], [3.0, 4.0]],
        [[5.0, 6.0], [7.0, 8.0]],
    ]
    assert hidden_vector(hidden, batch_index=1, position=0) == (5.0, 6.0)


def test_hidden_vector_takes_the_last_row_of_a_sequence() -> None:
    assert hidden_vector([[1.0, 2.0], [3.0, 4.0]]) == (3.0, 4.0)
    assert hidden_vector(([5.0, 6.0], "cache")) == (5.0, 6.0)


def test_mlx_shaped_block_reads_only_the_probe_vector() -> None:
    import numpy as np

    class Prefill:
        ndim = 3

        def __getitem__(self, index: tuple[int, int]) -> np.ndarray:
            assert index == (1, 1)
            return np.array([8.0, 9.0])

        def tolist(self) -> None:
            pytest.fail("transferred the entire prefill")

    assert hidden_vector(Prefill(), batch_index=1, position=1) == (8.0, 9.0)
