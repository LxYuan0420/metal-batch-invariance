"""Exercise the completions wire protocol against an isolated HTTP server."""

import json
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from mbi.backends.http import HttpBackend
from mbi.cli import main
from mbi.metrics import compare_pair, summarize
from mbi.prompts import build_prompts, dumps_prompts
from mbi.report import render_markdown
from mbi.store import read_run, write_run
from mbi.types import Generation, HttpCompletion, Sampling

Reply = Callable[[dict], dict | bytes]


@pytest.fixture(autouse=True)
def bypass_loopback_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")


@contextmanager
def serve(
    reply: Reply, *, route: str = "/v1/completions", status: int = 200, location: str | None = None
) -> Generator[str, None, None]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "stub/1.7"
        sys_version = ""

        def do_POST(self) -> None:
            if self.path != route:
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            response = reply(request)
            data = response if isinstance(response, bytes) else json.dumps(response).encode()
            self.send_response(status)
            if location is not None:
                self.send_header("Location", location)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            reply({"method": "GET"})
            self.send_error(405)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            worker.join()


def test_requests_overlap_and_results_keep_input_order() -> None:
    barrier = threading.Barrier(3, timeout=10)

    def reply(request: dict) -> dict:
        barrier.wait()
        return {
            "choices": [{"text": request["prompt"]}],
            "usage": {"completion_tokens": 1},
            "system_fingerprint": request["prompt"],
        }

    with serve(reply) as url:
        backend = HttpBackend("model", base_url=url, mode="text")
        prompts = ["third", "second", "first"]
        rows = backend.generate(prompts, sampling=Sampling())
        assert [row.text for row in rows] == prompts
        assert backend.http_manifest().fingerprints == tuple(sorted(prompts))
        backend.close()
        backend.close()


@pytest.mark.parametrize(
    ("mode", "basis"), [("standard", "token_pieces"), ("token-ids", "token_ids"), ("text", "text")]
)
def test_cli_run_report_and_replay_against_server(mode: str, basis: str, tmp_path: Path) -> None:
    requests: list[dict] = []

    def reply(request: dict) -> dict:
        requests.append(request)
        choice: dict = {"text": "hi"}
        if mode != "text":
            choice["logprobs"] = {
                "tokens": ["token_id:12"],
                "token_logprobs": [-0.25],
                "top_logprobs": [{"token_id:12": -0.25}],
            }
        if mode == "token-ids":
            choice["token_ids"] = [12]
        return {"choices": [choice], "usage": {"completion_tokens": 1}, "system_fingerprint": "f1"}

    run, replay = tmp_path / "run.jsonl", tmp_path / "replay.jsonl"
    md, report = tmp_path / "report.md", tmp_path / "report.json"
    with serve(reply) as url:
        assert (
            main(
                [
                    "run",
                    "--backend",
                    "http",
                    "--model",
                    "local",
                    "--base-url",
                    url,
                    "--http-mode",
                    mode,
                    "--limit",
                    "1",
                    "--batch-sizes",
                    "1,2",
                    "--slots",
                    "0",
                    "--out",
                    str(run),
                ]
            )
            == 0
        )
        manifest, rows = read_run(run)
        assert manifest.http is not None and manifest.http.base_url == url
        assert manifest.http.mode == mode and manifest.http.fingerprints == ("f1",)
        assert manifest.http.servers[0] == "stub/1.7"
        assert len(rows) == 2
        for row in rows:
            completion = row.completion
            assert isinstance(completion, HttpCompletion)
            assert completion.comparison_basis == basis and row.output_tokens == 1
            if mode == "standard":
                assert completion.token_pieces == ("token_id:12",)
                assert completion.top_piece_logprobs == ((("token_id:12", -0.25),),)
            if mode == "token-ids":
                assert (
                    completion.token_ids == (12,) and completion.top_logprobs[0][0].token_id == 12
                )
        assert main(["report", str(run), "--report", str(md), "--json", str(report)]) == 0
        (pair,) = json.loads(report.read_text())["pairs"]
        assert pair["comparison_basis"] == basis and pair["identical"]
        assert pair["max_abs_logprob"] == (None if mode == "text" else 0.0)
        assert "concurrent client requests" in md.read_text()
        if mode == "text":
            wrong_mode = replace(manifest, http=replace(manifest.http, mode="token-ids"))
            with pytest.raises(ValueError, match="requested mode"):
                write_run(run, wrong_mode, rows)
            assert read_run(run) == (manifest, rows)
        before = len(requests)
        assert main(["replay", str(run), "--out", str(replay)]) == 2
        assert len(requests) == before and not replay.exists()
        assert main(["replay", str(run), "--out", str(replay), "--base-url", url]) == 0
        assert [row.completion for row in read_run(replay)[1]] == [row.completion for row in rows]
    for request in requests:
        assert request["model"] == "local" and request["temperature"] == 0
        assert ("logprobs" in request) == (mode != "text")
        assert request.get("return_token_ids", False) == (mode == "token-ids")
        assert request.get("return_tokens_as_token_ids", False) == (mode == "token-ids")


@pytest.mark.parametrize(
    ("count", "options", "error"),
    [
        (2, ["--batch-sizes", "1,4", "--slots", "4"], "slot out of range"),
        (1, ["--batch-sizes", "1,4"], "filler prompt"),
        (2, ["--batch-sizes", "1", "--limit", "-1"], "limit must be positive"),
        (2, ["--batch-sizes", "1,129"], "concurrency limit"),
    ],
)
def test_invalid_sweep_sends_no_requests(
    count: int,
    options: list[str],
    error: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[dict] = []

    def reply(request: dict) -> dict:
        requests.append(request)
        return {"choices": [{"text": "hi"}], "usage": {"completion_tokens": 1}}

    prompts, out = tmp_path / "prompts.jsonl", tmp_path / "run.jsonl"
    prompts.write_text(dumps_prompts(build_prompts(count)))
    args = ["run", "--backend", "http", "--model", "local", "--http-mode", "text"]
    args.extend(["--prompts", str(prompts), "--out", str(out)])
    with serve(reply) as url:
        code = main([*args, "--base-url", url, *options])
    assert not requests
    assert code == 2 and error in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("mode", "choice", "count"),
    [
        ("standard", {"text": ""}, 0),
        ("text", {"text": "partial"}, 1),
        ("token-ids", {"text": "", "token_ids": []}, 0),
    ],
)
def test_filtered_completion_aborts_run(
    mode: str, choice: dict, count: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    response = {
        "choices": [dict(choice, finish_reason="content_filter")],
        "usage": {"completion_tokens": count},
    }
    out = tmp_path / "run.jsonl"
    args = ["run", "--backend", "http", "--model", "local", "--http-mode", mode]
    args.extend(["--limit", "1", "--batch-sizes", "1", "--out", str(out)])
    with serve(lambda _: response) as url:
        code = main([*args, "--base-url", url])
    assert code == 2 and "content_filter" in capsys.readouterr().err
    assert not out.exists()


def test_empty_stop_is_valid() -> None:
    response = {
        "choices": [{"text": "", "finish_reason": "stop"}],
        "usage": {"completion_tokens": 0},
    }
    with serve(lambda _: response) as url:
        (result,) = HttpBackend("local", base_url=url).generate(["x"], sampling=Sampling())
    assert result.text == "" and result.output_count == 0


def test_token_boundaries_and_text_equality_report_distinct_observations() -> None:
    def generation(text: str, pieces: tuple[str, ...] | None = None) -> Generation:
        comp = HttpCompletion((), (), (), text, pieces, 2 if pieces is None else None)
        return Generation("p000", 0, 0, 1, comp, 0.01, 2)

    parts = compare_pair(generation("abc", ("ab", "c")), generation("abc", ("a", "bc")))
    assert not parts.identical and parts.first_divergence == 0
    text = compare_pair(generation("abc"), generation("xyz"))
    assert not text.identical and text.first_divergence is None
    assert "No divergent pairs" not in render_markdown(summarize([text]), [text])
    with pytest.raises(ValueError, match="cannot compare"):
        compare_pair(generation("abc"), generation("abc", ("ab", "c")))
    with pytest.raises(ValueError, match="cannot pool"):
        summarize([parts, text])


@pytest.mark.parametrize(
    ("choice", "mode", "message"),
    [
        ({"text": "hi"}, "text", "usage.completion_tokens"),
        ({"text": "hi"}, "token-ids", "numeric IDs"),
        ({"text": "hi", "logprobs": {"tokens": ["hi"]}}, "token-ids", "token_id:<integer>"),
        ({"text": "hi", "token_ids": [False]}, "standard", "nonnegative token ID"),
        (
            {"text": "hi", "token_ids": [1], "logprobs": {"tokens": ["token_id:2"]}},
            "token-ids",
            "disagree",
        ),
        (
            {"text": "hi", "logprobs": {"tokens": ["hi"], "token_logprobs": [float("nan")]}},
            "standard",
            "finite",
        ),
    ],
)
def test_invalid_server_evidence(choice: dict, mode: str, message: str) -> None:
    with serve(lambda _: {"choices": [choice]}) as url, pytest.raises(ValueError, match=message):
        HttpBackend("local", base_url=url, mode=mode).generate(["x"], sampling=Sampling())


def test_preserves_missing_logprobs_without_assuming_zero() -> None:
    response = {
        "text": "hi!",
        "logprobs": {
            "tokens": ["hi", "!"],
            "token_logprobs": [None, -0.0],
            "top_logprobs": [None, {"!": -0.0}],
        },
    }
    with serve(lambda _: {"choices": [response]}) as url:
        backend = HttpBackend("local", base_url=url)
        (result,) = backend.generate(["hi"], sampling=Sampling())
        assert result.chosen_logprobs == (None, -0.0) and result.token_pieces == ("hi", "!")
        assert result.top_piece_logprobs == ((), (("!", -0.0),))
        a = Generation("p", 0, 0, 1, result, 0.01, 2)
        metrics = compare_pair(a, replace(a, batch_size=2))
        assert metrics.max_abs_logprob == 0.0 and metrics.partial_kl == 0.0


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/data",
        "http://key@host/v1",
        "http://host/?api_key=x",
        "https://host/v1#fragment",
        "https://host:99999",
        "/v1",
    ],
)
def test_rejects_invalid_base_url(url: str) -> None:
    with pytest.raises(ValueError):
        HttpBackend("model", base_url=url)


@pytest.mark.parametrize(
    ("suffix", "route"),
    [
        ("", "/v1/completions"),
        ("/v1/", "/v1/completions"),
        ("/v1/completions", "/v1/completions"),
        ("/custom/v1", "/custom/v1/completions"),
        ("/completions", "/completions"),
    ],
)
def test_endpoint_paths_and_standard_text_fallback(suffix: str, route: str) -> None:
    def reply(_: dict) -> dict:
        return {"choices": [{"text": "hi", "logprobs": None}], "usage": {"completion_tokens": 1}}

    with serve(reply, route=route) as url:
        backend = HttpBackend("local", base_url=url.removesuffix("/v1") + suffix)
        (result,) = backend.generate(["hi"], sampling=Sampling())
        assert result.comparison_basis == "text" and result.text_token_count == 1
        assert backend.http_manifest().fingerprints == ()


def test_standard_numeric_ids_and_lexical_top_alternatives(tmp_path: Path) -> None:
    response = {
        "text": "x",
        "token_ids": [10],
        "logprobs": {"tokens": ["x"], "top_logprobs": [{"x": -0.1, "y": -2.4}]},
    }
    out = tmp_path / "numeric.jsonl"
    with serve(lambda _: {"choices": [response]}) as url:
        assert (
            main(
                [
                    "run",
                    "--backend",
                    "http",
                    "--base-url",
                    url,
                    "--model",
                    "local",
                    "--limit",
                    "1",
                    "--batch-sizes",
                    "1",
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
    comp = read_run(out)[1][0].completion
    assert isinstance(comp, HttpCompletion) and comp.token_ids == (10,)
    assert comp.top_piece_logprobs == ((("x", -0.1), ("y", -2.4)),) and not comp.chosen_logprobs


def test_token_id_alternatives_have_stable_numeric_order() -> None:
    response = {
        "text": "x",
        "token_ids": [2],
        "logprobs": {
            "tokens": ["token_id:2"],
            "top_logprobs": [{"token_id:10": -1.4, "token_id:2": -0.2}],
        },
    }
    with serve(lambda _: {"choices": [response]}) as url:
        backend = HttpBackend("local", base_url=url, mode="token-ids")
        (result,) = backend.generate(["x"], sampling=Sampling())
        assert [(v.token_id, v.logprob) for v in result.top_logprobs[0]] == [(2, -0.2), (10, -1.4)]
        response["logprobs"] = None
        (result,) = backend.generate(["x"], sampling=Sampling())
        assert result.token_ids == (2,) and result.top_logprobs == result.chosen_logprobs == ()


@pytest.mark.parametrize("suffix", ["/v1/chat/completions", "/v1?", "/v1#", ":/v1", "/v1\x00"])
def test_rejects_ambiguous_endpoint(suffix: str) -> None:
    with pytest.raises(ValueError):
        HttpBackend("model", base_url="http://localhost" + suffix)


def test_redirect_cannot_forward_a_request() -> None:
    received: list[dict] = []

    def destination(request: dict) -> dict:
        received.append(request)
        return {}

    with (
        serve(destination) as other,
        serve(lambda _: {}, status=302, location=other + "/completions") as origin,
        pytest.raises(ValueError, match="HTTP 302"),
    ):
        HttpBackend("local", base_url=origin).generate(["private prompt"], sampling=Sampling())
    assert received == []


@pytest.mark.parametrize(
    ("status", "payload", "message"),
    [
        (400, {}, "HTTP 400"),
        (500, {}, "HTTP 500"),
        (200, b"not JSON", "Expecting value"),
        (
            200,
            {"choices": [{"text": "hi", "token_ids": [1]}], "usage": {"completion_tokens": 2}},
            "disagree",
        ),
    ],
)
def test_server_errors_preserve_existing_run(
    status: int,
    payload: dict | bytes,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "keep.jsonl"
    out.write_bytes(b"previous run")
    with serve(lambda _: payload, status=status) as url:
        assert (
            main(
                [
                    "run",
                    "--backend",
                    "http",
                    "--base-url",
                    url,
                    "--model",
                    "local",
                    "--limit",
                    "1",
                    "--batch-sizes",
                    "1",
                    "--out",
                    str(out),
                ]
            )
            == 2
        )
    assert message in capsys.readouterr().err and out.read_bytes() == b"previous run"
