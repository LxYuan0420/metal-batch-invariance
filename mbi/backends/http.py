"""Send greedy completions as concurrent, independent HTTP requests."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from mbi.backends.base import batch_size
from mbi.manifest import HttpManifest
from mbi.types import HttpCompletion, Sampling, TokenLogprob

_REQUEST_TIMEOUT_S = 60
_MAX_CONCURRENT_REQUESTS = 128
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    """Only the selected completions endpoint may receive a prompt."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def _urls(base_url: str) -> tuple[str, str]:
    url = urlsplit(base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or "?" in base_url
        or "#" in base_url
        or url.netloc.endswith(":")
        or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in base_url)
    ):
        raise ValueError("use an HTTP(S) API root without credentials, query or fragment")
    _ = url.port  # urllib validates the port on access.
    path = url.path.rstrip("/") or "/v1"
    if path.endswith(("/chat", "/chat/completions")):
        raise ValueError("use a text completions API root or endpoint")
    location = urlunsplit((url.scheme, url.netloc, path, "", ""))
    endpoint = location if path.endswith("/completions") else f"{location}/completions"
    return location, endpoint


@dataclass(frozen=True)
class _Response:
    completion: HttpCompletion
    server: str | None
    fingerprint: str | None


def _items(value: object, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"expected a list for {field}")
    return value


def _id(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative token ID")
    return value


def _wire_id(piece: str) -> int:
    prefix, sep, number = piece.partition(":")
    if prefix != "token_id" or not sep or not number.isascii() or not number.isdecimal():
        raise ValueError("expected a token_id:<integer> token from the server")
    token_id = int(number)
    if str(token_id) != number:
        raise ValueError("expected a canonical token_id:<integer> token")
    return token_id


def _logprob(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a finite numeric logprob")
    return float(value)


def _parse(payload: object, mode: str) -> tuple[HttpCompletion, str | None]:
    if not isinstance(payload, dict):
        raise ValueError("completion response must be an object")
    choices = _items(payload.get("choices"), "choices")
    if len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("expected a single completion choice")
    choice = choices[0]
    if choice.get("finish_reason") == "content_filter":
        raise ValueError("server withheld completion content (finish_reason=content_filter)")
    text = choice.get("text")
    if not isinstance(text, str):
        raise ValueError("expected completion text")
    fingerprint = payload.get("system_fingerprint")
    if fingerprint is not None and not isinstance(fingerprint, str):
        raise ValueError("invalid system_fingerprint")
    usage = payload.get("usage")
    count = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("invalid usage.completion_tokens")
    result = _evidence(choice, text, count, mode)
    if count is not None and result.output_count != count:
        raise ValueError("returned tokens disagree with usage.completion_tokens")
    return result, fingerprint.strip() if fingerprint else None


def _evidence(choice: dict[str, Any], text: str, count: int | None, mode: str) -> HttpCompletion:
    raw_ids = None if mode == "text" else choice.get("token_ids")
    ids = None if raw_ids is None else tuple(_id(x) for x in _items(raw_ids, "token_ids"))
    probs = choice.get("logprobs")
    if probs is None or mode == "text":
        probs = {}
    if not isinstance(probs, dict):
        raise ValueError("expected a logprobs object")
    raw_pieces = probs.get("tokens")
    pieces = None if raw_pieces is None else tuple(_items(raw_pieces, "tokens"))
    if pieces is not None and not all(isinstance(s, str) for s in pieces):
        raise ValueError("returned token pieces must be strings")
    if ids is not None and pieces is not None and len(ids) != len(pieces):
        raise ValueError("returned token IDs and pieces differ in length")
    if mode == "token-ids" and pieces is not None:
        wire_ids = tuple(_wire_id(s) for s in pieces)
        if ids is not None and wire_ids != ids:
            raise ValueError("returned token IDs disagree with encoded token pieces")
        ids = wire_ids
    if mode == "token-ids" and ids is None:
        raise ValueError("token-ids mode requires numeric IDs from the server")
    if mode == "text" or (ids is None and pieces is None):
        if count is None:
            raise ValueError("text-only completions require usage.completion_tokens")
        return HttpCompletion((), (), (), text, text_token_count=count)
    selected = probs.get("token_logprobs")
    chosen: tuple[float | None, ...] = ()
    if selected is not None:
        values = _items(selected, "token_logprobs")
        chosen = tuple(None if item is None else _logprob(item) for item in values)
    id_steps: list[tuple[TokenLogprob, ...]] = []
    piece_steps: list[tuple[tuple[str, float], ...]] = []
    raw_steps = probs.get("top_logprobs")
    if raw_steps is not None:
        steps = _items(raw_steps, "top_logprobs")
        if steps and len(steps) != len(ids if ids is not None else pieces or ()):
            raise ValueError("top logprob steps differ from the observed output length")
        for step in steps:
            if step is not None and not isinstance(step, dict):
                raise ValueError("expected a top_logprobs map or null")
            items = ((key, _logprob(value)) for key, value in (step or {}).items())
            if mode == "token-ids":
                numeric = sorted((_wire_id(key), lp) for key, lp in items)
                id_steps.append(tuple(TokenLogprob(key, lp) for key, lp in numeric))
            else:
                piece_steps.append(tuple(sorted(items)))
    return HttpCompletion(
        ids or (),
        chosen,
        tuple(id_steps) if any(id_steps) else (),
        text,
        token_pieces=pieces if ids is None else None,
        top_piece_logprobs=tuple(piece_steps) if any(piece_steps) else (),
    )


class HttpBackend:
    """One in-flight request per logical batch row. Scheduling belongs to the server."""

    name = "http"

    def __init__(self, model: str, *, base_url: str, mode: str = "standard") -> None:
        if mode not in ("standard", "token-ids", "text"):
            raise ValueError(f"unknown HTTP mode {mode!r}")
        self.model = model
        self.base_url, self._endpoint = _urls(base_url)
        self.mode = mode
        self._servers: set[str] = set()
        self._fingerprints: set[str] = set()

    def prepare(self, batch_size: int, sampling: Sampling) -> None:
        """Check the largest group before sending any requests."""
        if batch_size > _MAX_CONCURRENT_REQUESTS:
            raise ValueError(
                f"HTTP batch size exceeds the concurrency limit of {_MAX_CONCURRENT_REQUESTS}"
            )

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[HttpCompletion, ...]:
        size = batch_size(prompts)
        self.prepare(size, sampling)
        with ThreadPoolExecutor(max_workers=size) as pool:
            responses = tuple(pool.map(partial(self._request, sampling=sampling), prompts))
        for response in responses:
            if response.server:
                self._servers.add(response.server)
            if response.fingerprint:
                self._fingerprints.add(response.fingerprint)
        return tuple(response.completion for response in responses)

    def _request(self, prompt: str, *, sampling: Sampling) -> _Response:
        body: dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "temperature": sampling.temperature,
            "max_tokens": sampling.max_tokens,
            "seed": sampling.seed,
        }
        if self.mode != "text":
            body["logprobs"] = sampling.top_logprobs
        if self.mode == "token-ids":
            body.update(return_token_ids=True, return_tokens_as_token_ids=True)
        request = Request(
            self._endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with build_opener(_NoRedirect()).open(request, timeout=_REQUEST_TIMEOUT_S) as reply:
                data = reply.read(_MAX_RESPONSE_BYTES + 1)
                server = reply.headers.get("Server", "").strip()
        except HTTPError as exc:
            exc.close()
            raise ValueError(f"completions endpoint returned HTTP {exc.code}") from exc
        except (OSError, HTTPException) as exc:
            raise ValueError(
                f"completions request failed: {exc.reason if isinstance(exc, URLError) else exc}"
            ) from exc
        if len(data) > _MAX_RESPONSE_BYTES:
            raise ValueError("completions response exceeds the size limit")
        completion, fingerprint = _parse(json.loads(data), self.mode)
        return _Response(completion, server, fingerprint)

    def http_manifest(self) -> HttpManifest:
        return HttpManifest(
            self.base_url,
            self.mode,
            tuple(sorted(self._servers)),
            tuple(sorted(self._fingerprints)),
        )

    def close(self) -> None:
        """Each generate call closes its connections and executor before returning."""
