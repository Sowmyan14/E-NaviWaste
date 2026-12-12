"""Keyword (SQLite FTS5) and vector search over reviewed passages, merged by reciprocal rank fusion.

The embedder is optional: without one only the keyword list is used. Visibility (review and expiry) is
checked again at query time, whatever the index holds.
"""
from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path

from . import config
from .profiles import Content
from .store import unpack_vector


def query_text(question: str | None, description: str, route: str | None) -> str:
    """The question if one was sent, else the category description plus the disposal route."""
    return question or f"{description} prepare for {route or 'recycle'}"


# Tagged "general" in data/ but written about phones only. Narrowed here because retagging the record
# would hide it until a person reviews it again; drop an entry once its `categories` says the same.
_PHONE_ONLY = frozenset({"passage.ncsc_second_hand.prepare"})


def _allowed_categories(category: str) -> set[str]:
    allowed = {category}
    if category not in config.APPLIANCE_CATEGORIES:
        allowed.add("general")
    return allowed


def keyword_search(con: sqlite3.Connection, text: str, allowed: set[str], content: Content) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9]+", text)
    if not tokens:
        return []
    match = " OR ".join(f'"{t}"' for t in tokens)
    rows = con.execute("SELECT passage_id, categories FROM passages_fts WHERE passages_fts MATCH ? "
                       "ORDER BY bm25(passages_fts)", (match,)).fetchall()
    found = [pid for pid, cats in rows if allowed & set(cats.split()) and content.visible_passage(pid)]
    return found[:config.TOP_EACH]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def vector_search(con: sqlite3.Connection, text: str, allowed: set[str], content: Content, embedder) -> list[str]:
    """Cosine similarity of at least MIN_COSINE, top TOP_EACH. Raises if the embedding call fails."""
    query_vec = embedder.embed(["search_query: " + text])[0]
    scored = []
    for pid, model, blob in con.execute("SELECT passage_id, model, vector FROM embeddings"):
        passage = content.visible_passage(pid)
        if model != embedder.model or passage is None or not allowed & set(passage.get("categories") or []):
            continue
        score = _cosine(query_vec, unpack_vector(blob))
        if score >= config.MIN_COSINE:
            scored.append((-score, pid))
    return [pid for _, pid in sorted(scored)[:config.TOP_EACH]]


def fuse(*ranked_lists: list[str]) -> list[str]:
    """Reciprocal rank fusion, score 1 / (RRF_K + rank); keep KEEP; ties broken by passage ID."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (config.RRF_K + rank)
    return [pid for pid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:config.KEEP]]


def retrieve(db_path: str | Path | None, content: Content, category: str, text: str, embedder=None) -> list[dict]:
    """Up to KEEP visible passages for the category (plus general). Empty means no explanation."""
    if db_path is None or not Path(db_path).exists():
        return []
    allowed = _allowed_categories(category)
    con = sqlite3.connect(str(db_path))
    try:
        lists = [keyword_search(con, text, allowed, content)]
        if embedder is not None:
            try:
                lists.append(vector_search(con, text, allowed, content, embedder))
            except Exception:  # a failed embedding call means no explanation, never a crash
                return []
        if category != "phone_tablet":  # before fusing, so another passage can take the free place
            lists = [[pid for pid in ranked if pid not in _PHONE_ONLY] for ranked in lists]
        return [content.passages[pid] for pid in fuse(*lists)]
    except sqlite3.DatabaseError:
        return []
    finally:
        con.close()
