"""A fake model client and embedder for tests; nothing here talks to Ollama."""
from __future__ import annotations

import json

from ewaste_rag.ollama_client import ModelTimeout, ModelUnavailable


class FakeModel:
    """reply: a string, a dict (sent as JSON), a callable(system, user, images, schema) or an exception."""

    def __init__(self, reply=None):
        self.reply = reply
        self.calls: list[dict] = []

    def chat(self, system, user, images, schema):
        self.calls.append({"system": system, "user": user, "images": images, "schema": schema})
        reply = self.reply(system, user, images, schema) if callable(self.reply) else self.reply
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def offline():
    return FakeModel(ModelUnavailable("offline"))


def timeout():
    return FakeModel(ModelTimeout("slow"))


class FakeEmbedder:
    """Maps texts to vectors by keyword so retrieval tests control similarity exactly."""
    model = "fake-embed"

    def __init__(self, table: dict[str, list[float]] | None = None, fail: bool = False, dim: int = 3):
        self.table, self.fail, self.dim = table or {}, fail, dim
        self.seen: list[str] = []

    def embed(self, texts):
        if self.fail:
            raise ModelUnavailable("embed down")
        self.seen.extend(texts)
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for key, value in self.table.items():
                if key in text:
                    vec = [a + b for a, b in zip(vec, value)] if any(vec) else list(value)
            out.append(vec)
        return out
