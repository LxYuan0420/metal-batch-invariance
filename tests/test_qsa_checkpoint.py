"""Check trained checkpoint replay bookkeeping and staged forward equivalence."""

from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from examples import qsa_checkpoint as probe
from examples.qsa_model import _capture_experts, _new_runtime
from examples.qwen4_weights import _period_keys


def test_weight_partition_keeps_lookup_rows_separate_and_rebases_layers() -> None:
    keys = [
        "model.embed_tokens.weight",
        "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
        "model.layers.3.self_attn.q_proj.weight",
        "model.layers.4.mlp.gate.weight",
        "model.layers.39.self_attn.k_norm.weight",
        "model.hyper_connection_mixer.hc_norm.weight",
        "lm_head.weight",
    ]
    index = dict.fromkeys(keys)
    assert dict(_period_keys(index, 0)) == {keys[0]: keys[0], keys[2]: keys[2]}
    assert dict(_period_keys(index, 4)) == {keys[3]: "model.layers.0.mlp.gate.weight"}
    assert dict(_period_keys(index, 36)) == {
        keys[4]: "model.layers.3.self_attn.k_norm.weight",
        keys[5]: keys[5],
        keys[6]: keys[6],
    }


def test_first_change_uses_layer_order_and_absolute_layer_numbers() -> None:
    ids = np.zeros((16, 3, 2), dtype=np.int32)
    changed = ids.copy()
    changed[8, 1, 1] = 5
    changed[0, 2, 1] = 1
    assert probe._changes(ids, changed, 4) == "layer 7, position 8"
    assert probe._changes(ids, ids, 1) == "none"


def test_verdict_distinguishes_changed_scores_from_unstable_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe, "_PREFIX", [1])
    monkeypatch.setattr(probe, "_SUFFIX", [2])
    monkeypatch.setattr(probe, "DEPTH", probe.PERIOD)
    monkeypatch.setattr(probe, "_VOCABULARY", 2)
    traces = {
        name: probe.Trace(
            experts=[np.zeros((2, probe.PERIOD, probe._EXPERTS_PER_TOKEN), dtype=np.int32)],
            groups=[np.tile(np.arange(probe.TOPK), (2, 1))],
            logits=np.array([1.0, 0.0], dtype=np.float32),
        )
        for name in probe._SCHEDULES
    }
    assert probe.report(traces)
    traces["short"].logits = np.array([1.0, 0.5], dtype=np.float32)
    assert not probe.report(traces)
    traces["repeat"].logits = traces["short"].logits
    with pytest.raises(ValueError, match="solo logits"):
        probe.report(traces)
    traces["repeat"].logits = traces["solo"].logits
    traces["long"].groups[0][0, 0] = 7
    with pytest.raises(ValueError, match="before the neighbor"):
        probe.report(traces)


@pytest.mark.metal
def test_staged_logits_match_the_eight_layer_paged_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run with the optional Qwen4 engine checkout, without pretrained weights."""
    mx = pytest.importorskip("mlx.core")
    fixture = pytest.importorskip("tests.attention.test_qwen4_qsa")
    worker = import_module("tests.attention.test_qwen4_hybrid")
    # NumPy cannot import a BF16 buffer. Widen only the fixture's result at readout.
    monkeypatch.setattr(
        worker, "np", SimpleNamespace(array=lambda x: np.array(x.astype(mx.float32)))
    )
    mx.random.seed(8007)
    template = fixture._tiny_qwen4_language_model(
        **(fixture.TINY_INDEXER | {"indexer_budget": 2048})
    )
    args = replace(template.args, num_experts_per_tok=2)
    build = type(template)
    reference = build(args)
    fixture._randomize(reference)
    reference.set_dtype(mx.bfloat16)
    mx.eval(reference.parameters())
    monkeypatch.setattr(probe, "DEPTH", args.num_hidden_layers)
    for other in ([], probe._SCHEDULES["short"], probe._SCHEDULES["long"]):
        model = build(args)
        model.update(reference.parameters())
        runtime, _ = _new_runtime(fixture, args, mx.bfloat16, probe._PAGES, probe.BLOCK)
        runtime.patch_model(model)
        groups = len(runtime.kv_scheduler_group_indices())
        states = len(runtime.state_scheduler_group_indices())
        kv = {
            key: [[4 * g + 2 * i, 4 * g + 2 * i + 1] for g in range(groups)]
            for i, key in enumerate(("a", "b"))
        }
        state = {
            key: [4 * groups + i * states + g for g in range(states)]
            for i, key in enumerate(("a", "b"))
        }
        steps = fixture._PagedQwen4Steps(
            reference, model, runtime, kv_blocks=kv, state_blocks=state, block_size=probe.BLOCK
        )
        # Capture the full forward before the readout. Project only each
        # request's last row so both paths use the same matmul shape.
        head = model.lm_head
        model.lm_head = import_module("mlx.nn").Identity()
        steps.run(("a",), [probe._PREFIX], 0)
        names = ("a", "b") if other else ("a",)
        final = [probe._SUFFIX, other] if other else [probe._SUFFIX]
        outputs = steps.run(names, final, 0)
        last = np.stack([actual[0, -1] for _, actual in outputs])
        expected = np.asarray(
            head(mx.array(last[None], dtype=mx.bfloat16))[0, 0].astype(mx.float32)
        )
        trace = probe.Trace()
        for start in range(0, probe.DEPTH, probe.PERIOD):
            window = replace(
                args,
                num_hidden_layers=probe.PERIOD,
                layer_types=args.layer_types[start : start + probe.PERIOD],
                ple_layer_ids=args.ple_layer_ids if start == 0 else [],
            )
            part = build(window)
            for index, layer in enumerate(part.model.layers):
                layer.update(reference.model.layers[start + index].parameters())
            part.model.embed_tokens.update(reference.model.embed_tokens.parameters())
            part.model.hyper_connection_mixer.update(
                reference.model.hyper_connection_mixer.parameters()
            )
            part.lm_head.update(reference.lm_head.parameters())
            probe._run(fixture, part, start, other, trace, _capture_experts(part))
        assert trace.logits is not None
        np.testing.assert_array_equal(trace.logits.view(np.uint32), expected.view(np.uint32))


@pytest.mark.metal
def test_isolated_quantized_prefill_keeps_native_solo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare both neighbor widths to the unmodified model, including the final readout."""
    mx = pytest.importorskip("mlx.core")
    fixture = pytest.importorskip("tests.attention.test_qwen4_qsa")
    nn = import_module("mlx.nn")
    mx.random.seed(8007)
    template = fixture._tiny_qwen4_language_model(
        **(fixture.TINY_INDEXER | {"indexer_budget": 2048})
    )
    args = replace(
        template.args,
        num_hidden_layers=probe.PERIOD,
        layer_types=template.args.layer_types[: probe.PERIOD],
        num_experts_per_tok=2,
    )
    model = type(template)(args)
    fixture._randomize(model)
    model.set_dtype(mx.bfloat16)
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda _, m: type(m) is nn.Linear and m.weight.shape[1] % 32 == 0,
    )
    monkeypatch.setattr(probe, "DEPTH", probe.PERIOD)
    calls = _capture_experts(model)
    original = nn.QuantizedLinear.__call__
    widths: set[int] = set()

    def measure(layer: Any, x: Any) -> Any:
        widths.add(x.shape[-2])
        return original(layer, x)

    monkeypatch.setattr(nn.QuantizedLinear, "__call__", measure)
    solo = probe.Trace()
    probe._run(fixture, model, 0, [], solo, calls)
    assert solo.logits is not None
    for neighbor in (probe._SCHEDULES["short"], probe._SCHEDULES["long"]):
        trace = probe.Trace()
        widths.clear()
        probe._run(fixture, model, 0, neighbor, trace, calls, isolate=True)
        assert {len(probe._SUFFIX), len(neighbor)} <= widths
        assert len(probe._SUFFIX) + len(neighbor) not in widths
        assert nn.QuantizedLinear.__call__ is measure
        np.testing.assert_array_equal(trace.experts, solo.experts)
        np.testing.assert_array_equal(trace.groups, solo.groups)
        assert trace.logits is not None
        np.testing.assert_array_equal(trace.logits.view(np.uint32), solo.logits.view(np.uint32))
