"""Compare sampler and trainer scores for the same observed tokens."""

import json
import math
from pathlib import Path

import pytest
from mbi.cli import main
from mbi.rl.ratios import check_ratios
from scripts.result_sources import read_json

_FIXTURES = Path(__file__).parent / "fixtures"
_LEGACY = str(_FIXTURES / "fake-v1-0.jsonl")
_CURRENT = str(_FIXTURES / "fake-v1-1.jsonl")
_ROW: dict[str, object] = {"prompt_id": "a", "token_ids": [1], "chosen_logprobs": [-1.0]}


def _write(path: Path, *rows: dict[str, object]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def test_ratios_follow_prompt_ids_and_weight_each_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Ratios of 1/2, 2, 2, 1, 1 distinguish trainer/sampler from the inverse.
    log_two = math.log(2)
    a = {"prompt_id": "a", "token_ids": [1, 2, 3]}
    b = {"prompt_id": "b", "token_ids": [4, 5]}
    sampler = _write(
        tmp_path / "sampler.jsonl",
        a | {"chosen_logprobs": [0.0, -log_two, -log_two]},
        b | {"chosen_logprobs": [-0.0, -0.25]},
    )
    trainer = _write(
        tmp_path / "trainer.jsonl",
        b | {"chosen_logprobs": [0.0, -0.25]},
        a | {"chosen_logprobs": [-log_two, 0.0, 0.0]},
    )
    assert main(["rl-check", sampler, trainer]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Exact chosen logprobs: 1/5"
    assert [float(line.rsplit(":", 1)[1]) for line in lines[1:]] == pytest.approx(
        [1.0, 0.5, (1.5 - log_two) / 5], rel=1e-5
    )


@pytest.mark.parametrize(("path", "count"), [(_LEGACY, 24), (_CURRENT, 48)])
def test_run_cells_keep_repeated_prompt_ids_distinct(
    path: str, count: int, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["rl-check", path, path]) == 0
    assert f"Exact chosen logprobs: {count}/{count}" in capsys.readouterr().out


def test_mismatched_runs_fail() -> None:
    assert main(["rl-check", _LEGACY, _CURRENT]) == 2


def test_run_checks_prompt_identity_even_when_all_scores_match(tmp_path: Path) -> None:
    header, *rows = map(json.loads, Path(_LEGACY).read_text().splitlines())
    other = _write(tmp_path / "other.jsonl", header | {"prompts_sha256": "0" * 64}, *rows)
    with pytest.raises(ValueError, match="different prompt corpora"):
        check_ratios(Path(_LEGACY), Path(other))


def test_recorded_teacher_scores_match_the_worked_example() -> None:
    result = check_ratios(_FIXTURES / "rl-sampler.jsonl", _FIXTURES / "rl-trainer.jsonl")
    assert result.exact == 24
    assert len(result.deviations) == 32
    assert result.deviations[0] == math.expm1(1 / 64)
    assert result.mean_kl_proxy == pytest.approx(2.75950144e-5)


@pytest.mark.parametrize("bits", [4, 8])
def test_archived_forward_pass_assigns_unit_ratios(tmp_path: Path, bits: int) -> None:
    path = _FIXTURES.parents[1] / "results" / f"rl-forward-m2-max-{bits}bit.json.gz"
    sampler, trainer = tmp_path / "sampler", tmp_path / "trainer"
    with sampler.open("w") as left, trainer.open("w") as right:
        for row in read_json(path)["rows"]:
            ids = {"prompt_id": row["prompt_id"], "token_ids": row["token_ids"]}
            print(json.dumps(ids | {"chosen_logprobs": row["sampler"]}), file=left)
            chosen = row["arms"]["combined"]["chosen"]
            print(json.dumps(ids | {"chosen_logprobs": chosen}), file=right)
    result = check_ratios(sampler, trainer)
    assert result.exact == len(result.deviations) == 6400
    assert not any(result.deviations)
    assert result.mean_kl_proxy == 0.0


def test_small_score_difference_survives_exponentiation(tmp_path: Path) -> None:
    delta = 1e-20
    left, right = tmp_path / "sampler", tmp_path / "trainer"
    _write(left, _ROW | {"chosen_logprobs": [-delta]})
    _write(right, _ROW | {"chosen_logprobs": [0.0]})
    result = check_ratios(left, right)
    assert result.deviations == (math.expm1(delta),)
    assert result.mean_kl_proxy == pytest.approx(5e-41, abs=0, rel=1e-12)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_ROW, _ROW],
        [_ROW | {"prompt_id": ""}],
        [_ROW | {"prompt_id": "other"}],
        [_ROW | {"token_ids": [2]}],
        [_ROW | {"token_ids": [True]}],
        [_ROW | {"batch_size": 2}],
        [_ROW | {"batch_size": 2, "slot": 2}],
        [{"prompt_id": "a", "token_ids": [1]}],
        [_ROW | {"chosen_logprobs": []}],
        [_ROW | {"chosen_logprobs": [None]}],
        [_ROW | {"chosen_logprobs": [math.nan]}],
        [_ROW | {"chosen_logprobs": [0.1]}],
    ],
)
def test_invalid_or_unpaired_evidence(tmp_path: Path, rows: list[dict[str, object]]) -> None:
    sampler = _write(tmp_path / "sampler.jsonl", _ROW)
    trainer = _write(tmp_path / "trainer.jsonl", *rows)
    assert main(["rl-check", sampler, trainer]) == 2


def test_prompt_that_stops_immediately_has_no_ratios(tmp_path: Path) -> None:
    path = tmp_path / "stop.jsonl"
    _write(path, _ROW | {"token_ids": [], "chosen_logprobs": []})
    with pytest.raises(ValueError, match="no scored tokens"):
        check_ratios(path, path)


@pytest.mark.parametrize("invalid", ["[]", '{"record_type":"generation"}'])
def test_invalid_exports_identify_the_source_line(tmp_path: Path, invalid: str) -> None:
    path = tmp_path / "scores.jsonl"
    path.write_text(f"\n{invalid}\n")
    with pytest.raises(ValueError, match=r"scores\.jsonl:2:"):
        check_ratios(path, path)


def test_ratio_overflow_is_an_input_error(tmp_path: Path) -> None:
    sampler = _write(tmp_path / "sampler.jsonl", _ROW | {"chosen_logprobs": [-1000.0]})
    trainer = _write(tmp_path / "trainer.jsonl", _ROW)
    assert main(["rl-check", sampler, trainer]) == 2


def test_plot_preserves_both_inputs(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    sampler = _write(tmp_path / "sampler.jsonl", _ROW)
    trainer = _write(tmp_path / "trainer.jsonl", _ROW | {"chosen_logprobs": [-0.5]})
    args = ["rl-check", sampler, trainer, "--plot"]
    for source in (sampler, trainer):
        before = Path(source).read_bytes()
        alias = tmp_path / f"{Path(source).stem}.png"
        alias.symlink_to(source)
        assert main([*args, str(alias)]) == 2
        assert Path(source).read_bytes() == before
    plot = tmp_path / "ratios.png"
    assert main([*args, str(plot)]) == 0
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
