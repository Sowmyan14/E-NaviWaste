"""Chat and embed calls to a local Ollama server, behind small interfaces that tests can fake.

Standard library only (urllib). Any host that is not loopback is refused, and proxies are ignored so
no request can leave the machine.
"""
from __future__ import annotations

import base64
import http.client
import ipaddress
import json
import socket
import urllib.error
import urllib.request
from typing import Protocol
from urllib.parse import urlparse

from . import config


class ModelUnavailable(Exception):
    """The local model could not answer (offline, error, bad reply)."""


class ModelTimeout(ModelUnavailable):
    pass


class UnsafeHostError(ValueError):
    pass


class ModelClient(Protocol):
    def chat(self, system: str, user: str, images: list[bytes], schema: dict) -> str: ...


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def check_loopback(url: str) -> str:
    """Return the URL without a trailing slash, or raise UnsafeHostError for a non-loopback host."""
    parts = urlparse(url)
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https") or not host:
        raise UnsafeHostError("OLLAMA_URL must be an http(s) URL on this machine")
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise UnsafeHostError("OLLAMA_URL must be a loopback address")
        except ValueError:
            raise UnsafeHostError("OLLAMA_URL must be a loopback address") from None
    return url.rstrip("/")


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            reply = json.loads(response.read())
    except (TimeoutError, socket.timeout):
        raise ModelTimeout("model call timed out") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise ModelTimeout("model call timed out") from None
        raise ModelUnavailable("model server unavailable") from None
    except (OSError, ValueError, RecursionError, http.client.HTTPException):
        raise ModelUnavailable("model server unavailable or sent a bad reply") from None
    if not isinstance(reply, dict):
        raise ModelUnavailable("model server sent a bad reply")
    return reply


class OllamaClient:
    def __init__(self, url: str = config.OLLAMA_URL, model: str = config.VLM_MODEL,
                 timeout: float = config.MODEL_TIMEOUT_S):
        self.url, self.model, self.timeout = check_loopback(url), model, timeout

    def chat(self, system: str, user: str, images: list[bytes], schema: dict) -> str:
        user_message: dict = {"role": "user", "content": user}
        if images:
            user_message["images"] = [base64.b64encode(img).decode() for img in images]
        reply = _post(f"{self.url}/api/chat", {
            "model": self.model, "stream": False, "format": schema,
            "messages": [{"role": "system", "content": system}, user_message],
            "options": {"temperature": config.TEMPERATURE, "num_ctx": config.NUM_CTX},
        }, self.timeout)
        message = reply.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ModelUnavailable("model sent no content")
        return content


class OllamaEmbedder:
    def __init__(self, url: str = config.OLLAMA_URL, model: str = config.EMBED_MODEL,
                 timeout: float = config.MODEL_TIMEOUT_S):
        self.url, self.model, self.timeout = check_loopback(url), model, timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        reply = _post(f"{self.url}/api/embed", {"model": self.model, "input": texts}, self.timeout)
        vectors = reply.get("embeddings")
        if (not isinstance(vectors, list) or len(vectors) != len(texts)
                or not all(isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v) for v in vectors)):
            raise ModelUnavailable("embedding server sent a bad reply")
        return vectors


class NullClient:
    """Used with --no-model: every call reports the model as unavailable."""

    def chat(self, system: str, user: str, images: list[bytes], schema: dict) -> str:
        raise ModelUnavailable("model disabled")
