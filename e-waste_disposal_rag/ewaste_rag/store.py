"""Build the SQLite file from data/, load reviewed content, review commands and the audit tables."""
from __future__ import annotations

import array
import hashlib
import json
import logging
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import yaml

from . import config
from .mapping import clean_label
from .profiles import Content, canonical_json, is_visible, record_hash, review_status

logger = logging.getLogger("ewaste_rag")

SCHEMA_CONTENT = """
CREATE TABLE sources (source_id TEXT PRIMARY KEY, url TEXT, use TEXT, license TEXT, title TEXT, last_checked TEXT);
CREATE TABLE categories (id TEXT PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE label_map (term TEXT, category TEXT, record_id TEXT);
CREATE TABLE category_profiles (key TEXT PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE maker_links (id TEXT PRIMARY KEY, record TEXT NOT NULL);
CREATE TABLE scenarios (id TEXT PRIMARY KEY, seq INTEGER, record TEXT NOT NULL);
CREATE TABLE passages (passage_id TEXT PRIMARY KEY, source_id TEXT, record TEXT NOT NULL);
CREATE VIRTUAL TABLE passages_fts USING fts5(passage_id UNINDEXED, categories UNINDEXED, text, tokenize='porter unicode61');
CREATE TABLE embeddings (passage_id TEXT PRIMARY KEY, model TEXT, dim INTEGER, vector BLOB);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""
SCHEMA_KEPT = """
CREATE TABLE IF NOT EXISTS audit (time TEXT, request_id TEXT, object_id TEXT, status TEXT, destination TEXT,
                                  passage_ids TEXT, versions TEXT);
CREATE TABLE IF NOT EXISTS unmatched_labels (label TEXT PRIMARY KEY, count INTEGER NOT NULL);
"""
CONTENT_TABLES = ("sources", "categories", "label_map", "category_profiles", "maker_links", "scenarios",
                  "passages", "passages_fts", "embeddings", "meta")


class BuildError(Exception):
    pass


# ---------------------------------------------------------------- loading data/

def _load_yaml(path: Path):
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise BuildError(f"{path}: not valid YAML ({exc.__class__.__name__})") from None


def _as_list(data, path: Path) -> list:
    if data is None:
        return []
    if not isinstance(data, list):
        raise BuildError(f"{path}: expected a list of records")
    return data


def load_data_dir(data_dir: Path) -> dict:
    data_dir = Path(data_dir)
    if not (data_dir / "sources.yaml").is_file():
        raise BuildError(f"{data_dir}: not a data directory (no sources.yaml)")
    out: dict = {"sources": [], "categories": [], "links": [], "scenarios": [], "profiles": [], "passages": []}
    for name, key in (("sources.yaml", "sources"), ("categories.yaml", "categories"),
                      ("maker_links.yaml", "links"), ("scenarios.yaml", "scenarios")):
        path = data_dir / name
        if path.exists():
            out[key] = _as_list(_load_yaml(path), path)
    for sub, key in (("profiles", "profiles"), ("passages", "passages")):
        for path in sorted((data_dir / sub).glob("*.yaml")):
            if path.name == "_template.yaml":  # a copy-me file, not a record
                continue
            record = _load_yaml(path)
            if not isinstance(record, dict):
                raise BuildError(f"{path}: expected one record")
            record["_file"] = path.name
            out[key].append(record)
    return out


def validate_data(data: dict) -> None:
    """Fail the build on broken references. Missing review or text is allowed (records stay hidden)."""
    sources = {s.get("source_id"): s for s in data["sources"]}
    if len(sources) != len(data["sources"]) or None in sources:
        raise BuildError("sources.yaml: source_id missing or repeated")
    ids: set[str] = set()
    for kind in ("categories", "links", "scenarios", "profiles", "passages"):
        for record in data[kind]:
            rid = record.get("id")
            if not rid or rid in ids:
                raise BuildError(f"{kind}: record id missing or repeated: {rid!r}")
            ids.add(rid)
    for kind in ("categories", "profiles"):  # one record per category: the table key
        names = [r.get("category") for r in data[kind]]
        repeated = sorted({str(n) for n in names if names.count(n) > 1})
        if repeated:
            raise BuildError(f"{kind}: more than one record for {', '.join(repeated)}")
    seen: dict[str, str] = {}
    for record in data["categories"]:
        cid = record.get("category")
        if cid not in config.CATEGORY_IDS:
            raise BuildError(f"{record['id']}: unknown category")
        for term in record.get("synonyms") or []:
            cleaned = clean_label(str(term))
            if seen.setdefault(cleaned, cid) != cid:
                raise BuildError(f"synonym {cleaned!r} belongs to two categories")
    for record in data["profiles"]:
        if record.get("category") not in (*config.CATEGORY_IDS, "_common", "_general"):
            raise BuildError(f"{record['id']}: unknown category")
        for item in record.get("items") or []:
            for sid in item.get("source_ids") or []:
                if sid not in sources:
                    raise BuildError(f"{record['id']}: item {item.get('id')} names an unknown source")
    for record in data["links"]:
        if record.get("category") not in config.CATEGORY_IDS:
            raise BuildError(f"{record['id']}: unknown category")
    for record in data["scenarios"]:
        if record.get("scope") not in ("any", "battery", "category"):
            raise BuildError(f"{record['id']}: scope must be any, battery or category")
        for cid in record.get("categories") or []:
            if cid not in config.CATEGORY_IDS:
                raise BuildError(f"{record['id']}: unknown category")
    for record in data["passages"]:
        source = sources.get(record.get("source_id"))
        if source is None:
            raise BuildError(f"{record['id']}: source is not in the registry")
        if "index" not in (source.get("use") or []):
            raise BuildError(f"{record['id']}: source {record['source_id']} does not allow indexing")
        for cid in record.get("categories") or []:
            if cid not in (*config.CATEGORY_IDS, "general"):
                raise BuildError(f"{record['id']}: unknown category")


# ---------------------------------------------------------------- build

def _connect(db_path: Path | str) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    return con


def _dump(record: dict) -> str:
    return json.dumps({k: v for k, v in record.items() if k != "_file"}, default=str, ensure_ascii=False)


def pack_vector(vector: list[float]) -> bytes:
    return array.array("f", vector).tobytes()


def unpack_vector(blob: bytes) -> list[float]:
    values = array.array("f")
    values.frombytes(blob)
    return values.tolist()


def build(data_dir: Path | str, db_path: Path | str, today: date, embedder=None) -> dict:
    """Rebuild the content tables; audit and unmatched_labels are kept. Returns counts."""
    data_dir = Path(data_dir)
    data = load_data_dir(data_dir)
    validate_data(data)
    # Only visible passages are indexed. Embed them before touching the database, so a failed embedding
    # call leaves the existing content in place (executescript commits, so a rollback cannot restore it).
    indexed = [r for r in data["passages"] if is_visible("passage", {k: v for k, v in r.items() if k != "_file"}, today)]
    vectors = embedder.embed(["search_document: " + r["text"] for r in indexed]) if embedder is not None and indexed else []
    # One explicit transaction, so a failure part way keeps the previous content. executescript would
    # commit, so the schema is run statement by statement.
    con = _connect(db_path)
    con.isolation_level = None
    try:
        con.execute("BEGIN IMMEDIATE")
        for table in CONTENT_TABLES:
            con.execute(f"DROP TABLE IF EXISTS {table}")
        for statement in (SCHEMA_CONTENT + SCHEMA_KEPT).split(";"):
            if statement.strip():
                con.execute(statement)
        for s in data["sources"]:
            con.execute("INSERT INTO sources VALUES (?,?,?,?,?,?)", (
                s["source_id"], s.get("url"), json.dumps(s.get("use") or []), s.get("license"),
                s.get("title"), str(s["last_checked"]) if s.get("last_checked") else None))
        for r in data["categories"]:
            con.execute("INSERT INTO categories VALUES (?,?)", (r["category"], _dump(r)))
            for term in r.get("synonyms") or []:
                con.execute("INSERT INTO label_map VALUES (?,?,?)", (clean_label(str(term)), r["category"], r["id"]))
        for r in data["profiles"]:
            con.execute("INSERT INTO category_profiles VALUES (?,?)", (r["category"], _dump(r)))
        for r in data["links"]:
            con.execute("INSERT INTO maker_links VALUES (?,?)", (r["id"], _dump(r)))
        for seq, r in enumerate(data["scenarios"]):
            con.execute("INSERT INTO scenarios VALUES (?,?,?)", (r["id"], seq, _dump(r)))
        for r in data["passages"]:
            con.execute("INSERT INTO passages VALUES (?,?,?)", (r["id"], r["source_id"], _dump(r)))
        for r in indexed:
            con.execute("INSERT INTO passages_fts VALUES (?,?,?)",
                        (r["id"], " ".join(r.get("categories") or []), r["text"]))
        if vectors:
            for r, vec in zip(indexed, vectors, strict=True):
                con.execute("INSERT INTO embeddings VALUES (?,?,?,?)", (r["id"], embedder.model, len(vec), pack_vector(vec)))
        sources_path = data_dir / "sources.yaml"
        sources_hash = hashlib.sha256(sources_path.read_bytes()).hexdigest() if sources_path.exists() else ""
        con.execute("INSERT INTO meta VALUES ('sources_hash', ?)", (sources_hash,))
        con.execute("INSERT INTO meta VALUES ('embed_model', ?)", (embedder.model if embedder else None,))
        con.execute("COMMIT")
    except sqlite3.Error as exc:
        raise BuildError(f"database write failed ({exc}); the database was not changed") from None
    finally:
        con.close()  # closing rolls back anything not committed
    visible = _visible_counts(load_content(db_path, today))
    return {"passages_indexed": len(indexed), **visible}


def _visible_counts(content: Content) -> dict:
    return {
        "records_visible": len(content.visible_hashes()),
        "records_total": len(content.profiles) + len(content.maker_links) + len(content.scenarios)
        + len(content.categories) + len(content.passages),
    }


# ---------------------------------------------------------------- loading for assess

def load_content(db_path: Path | str | None, today: date) -> Content:
    """Load every stored record; the review gate is applied when the content is read."""
    if db_path is None:
        return Content(today=today)
    if not Path(db_path).exists():
        logger.warning("no database at %s; run `build`. No reviewed content will be shown.", db_path)
        return Content(today=today)
    con = None
    try:
        con = _connect(db_path)
        content = Content(today=today)
        for row in con.execute("SELECT * FROM sources"):
            content.sources[row["source_id"]] = {
                "source_id": row["source_id"], "url": row["url"], "use": json.loads(row["use"] or "[]"),
                "license": row["license"], "title": row["title"], "last_checked": row["last_checked"]}
        content.categories = {r["id"]: json.loads(r["record"]) for r in con.execute("SELECT * FROM categories")}
        content.profiles = {r["key"]: json.loads(r["record"]) for r in con.execute("SELECT * FROM category_profiles")}
        content.maker_links = [json.loads(r["record"]) for r in con.execute("SELECT * FROM maker_links ORDER BY id")]
        content.scenarios = [json.loads(r["record"]) for r in con.execute("SELECT * FROM scenarios ORDER BY seq")]
        content.passages = {r["passage_id"]: json.loads(r["record"]) for r in con.execute("SELECT * FROM passages")}
        row = con.execute("SELECT value FROM meta WHERE key='sources_hash'").fetchone()
        content.sources_hash = row["value"] if row else ""
        return content
    except sqlite3.DatabaseError as exc:
        logger.warning("cannot read %s (%s). No reviewed content will be shown.", db_path, exc)
        return Content(today=today)
    finally:
        if con is not None:
            con.close()


# ---------------------------------------------------------------- audit and unmatched labels

def _write_kept(db_path: Path | str, sql: str, values: tuple) -> None:
    """Best effort: a locked, read-only or damaged database must never cost the user their guidance."""
    try:
        con = _connect(db_path)
        try:
            with con:
                con.executescript(SCHEMA_KEPT)
                con.execute(sql, values)
        finally:
            con.close()
    except (sqlite3.Error, OSError) as exc:
        logger.warning("could not write to %s (%s)", db_path, exc)


def record_audit(db_path: Path | str | None, request_id: str | None, object_id: str, status: str,
                 destination: str | None, passage_ids: list[str], versions: dict) -> None:
    """What was returned. Never images, never question text."""
    if db_path is None or not Path(db_path).exists():
        return
    _write_kept(db_path, "INSERT INTO audit VALUES (?,?,?,?,?,?,?)", (
        datetime.now(timezone.utc).isoformat(timespec="seconds"), request_id, object_id, status,
        destination, json.dumps(passage_ids), json.dumps(versions)))


def record_unmatched(db_path: Path | str | None, cleaned_label: str) -> None:
    """Count a screened, cleaned label that no reviewed synonym matched."""
    if db_path is None or not Path(db_path).exists() or not cleaned_label:
        return
    _write_kept(db_path, "INSERT INTO unmatched_labels VALUES (?,1) ON CONFLICT(label) DO UPDATE SET count = count + 1",
                (cleaned_label,))


def expiring_soon(data_dir: Path | str, today: date, within_days: int = config.EXPIRY_WARN_DAYS) -> list[tuple[str, date]]:
    """(record ID, last day it is shown) for reviewed records that are visible today but expire within the window."""
    data = load_data_dir(Path(data_dir))
    out = []
    for key in ("categories", "links", "scenarios", "profiles", "passages"):
        for r in data[key]:
            record = {k: v for k, v in r.items() if k != "_file"}
            if review_status(record, today) != "ok":
                continue
            last_day = date.fromisoformat(str(record["review"]["reviewed_on"])) + timedelta(days=config.REVIEW_DAYS)
            if (last_day - today).days <= within_days:
                out.append((record["id"], last_day))
    return sorted(out, key=lambda item: (item[1], item[0]))


# ---------------------------------------------------------------- review commands

_ID_LINE = r"^(\s*)(- )?id:\s*[\"']?{}[\"']?\s*$"


def find_record(data_dir: Path | str, record_id: str) -> tuple[Path, dict] | None:
    data = load_data_dir(Path(data_dir))
    kind_files = {"categories": "categories.yaml", "links": "maker_links.yaml", "scenarios": "scenarios.yaml"}
    for kind, records in data.items():
        for record in records:
            if record.get("id") == record_id:
                name = record.get("_file") or kind_files.get(kind)
                if name is None:
                    continue
                sub = {"profiles": "profiles", "passages": "passages"}.get(kind)
                path = Path(data_dir) / sub / name if sub else Path(data_dir) / name
                return path, {k: v for k, v in record.items() if k != "_file"}
    return None


def show_record(data_dir: Path | str, record_id: str, today: date) -> dict:
    """Everything a reviewer needs: the record, its hash and its review status."""
    found = find_record(data_dir, record_id)
    if found is None:
        raise BuildError("no record with that ID")
    path, record = found
    return {"file": str(path), "hash": record_hash(record), "status": review_status(record, today), "record": record}


def approve_record(data_dir: Path | str, record_id: str, reviewer: str, today: date) -> str:
    """Write reviewer, reviewed_on and hash into the record's YAML file. Only a person runs this."""
    found = find_record(data_dir, record_id)
    if found is None:
        raise BuildError("no record with that ID")
    path, record = found
    author = record.get("author")
    if not author or not str(author).strip():
        raise BuildError("the record has no author; the person who wrote it must be named first")
    if not reviewer.strip() or reviewer.strip().lower() == str(author).strip().lower():
        raise BuildError("the reviewer must be a different person from the author")
    review = {"reviewer": reviewer.strip(), "reviewed_on": today.isoformat(), "hash": record_hash(record)}
    line = "review: {" + ", ".join(f"{k}: {json.dumps(v)}" for k, v in review.items()) + "}"
    lines = path.read_text(encoding="utf-8").split("\n")
    path.write_text("\n".join(_set_review_line(lines, record_id, line)), encoding="utf-8")
    return record_hash(record)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _set_review_line(lines: list[str], record_id: str, new_line: str) -> list[str]:
    pattern = re.compile(_ID_LINE.format(re.escape(record_id)))
    for start, text in enumerate(lines):
        match = pattern.match(text)
        if match:
            break
    else:
        raise BuildError("record not found in its file")
    key_indent = len(match.group(1)) + (2 if match.group(2) else 0)
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].strip() and not lines[i].lstrip().startswith("#") and _indent(lines[i]) < key_indent:
            end = i
            break
        if lines[i].strip() == "---":
            end = i
            break
    for i in range(start + 1, end):
        if lines[i].startswith(" " * key_indent + "review:") and _indent(lines[i]) == key_indent:
            stop = i + 1
            while stop < end and lines[stop].strip() and _indent(lines[stop]) > key_indent:
                stop += 1
            return lines[:i] + [" " * key_indent + new_line] + lines[stop:]
    insert_at = end
    while insert_at > start + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    return lines[:insert_at] + [" " * key_indent + new_line] + lines[insert_at:]
