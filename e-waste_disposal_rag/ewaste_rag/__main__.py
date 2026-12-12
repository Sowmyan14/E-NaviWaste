"""Command line: build the database, assess a request, review records. No web server."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from . import config, store
from .ollama_client import ModelUnavailable


def _today(value: date | None) -> date:
    return value or date.today()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ewaste_rag", description="Safe disposal preparation guidance.")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build the SQLite file from data/")
    build.add_argument("--data", default=config.DEFAULT_DATA_DIR)
    build.add_argument("--db", default=config.DEFAULT_DB)
    build.add_argument("--today", type=date.fromisoformat, help="override today's date (YYYY-MM-DD)")
    build.add_argument("--embed", action="store_true",
                       help=f"also store embeddings from {config.EMBED_MODEL} in Ollama (keyword-only without it)")
    build.add_argument("--ollama-url", default=config.OLLAMA_URL)

    assess = sub.add_parser("assess", help="assess a request file")
    assess.add_argument("request", help="path to the request JSON, or - for stdin")
    assess.add_argument("--db", default=config.DEFAULT_DB)
    assess.add_argument("--today", type=date.fromisoformat)
    assess.add_argument("--no-model", action="store_true", help="skip Ollama (synonyms and rules only)")
    assess.add_argument("--no-explanation", action="store_true", help="switch the generated explanation off")
    assess.add_argument("--embed", action="store_true", help="use stored embeddings (needs `build --embed`)")
    assess.add_argument("--ollama-url", default=config.OLLAMA_URL)

    review = sub.add_parser("review", help="show or approve a record (approve is for people only)")
    rsub = review.add_subparsers(dest="action", required=True)
    for name in ("show", "approve"):
        p = rsub.add_parser(name)
        p.add_argument("record_id")
        p.add_argument("--data", default=config.DEFAULT_DATA_DIR)
        p.add_argument("--today", type=date.fromisoformat)
    rsub.choices["approve"].add_argument("--reviewer", required=True, help="the reviewer's name")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "build":
            return _build(args)
        if args.command == "assess":
            return _assess(args)
        return _review(args)
    except store.BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ModelUnavailable as exc:  # e.g. build --embed without the embedding model; nothing was changed
        print(f"error: {exc}; the database was not changed", file=sys.stderr)
        return 1


def _build(args) -> int:
    embedder = None
    if args.embed:
        from .ollama_client import OllamaEmbedder
        embedder = OllamaEmbedder(args.ollama_url)
    today = _today(args.today)
    counts = store.build(args.data, args.db, today, embedder=embedder)
    print(json.dumps(counts))
    expiring = store.expiring_soon(args.data, today)
    if expiring:  # reviews expire together, so content can vanish all at once
        print(f"warning: {len(expiring)} reviewed records stop being shown between {expiring[0][1]} and "
              f"{expiring[-1][1]}; review them again before then (first: {expiring[0][0]})", file=sys.stderr)
    return 0


def _assess(args) -> int:
    from .api import Deps, assess
    from .ollama_client import NullClient, OllamaClient, OllamaEmbedder, UnsafeHostError

    try:
        text = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8")
        raw = json.loads(text)
    except OSError as exc:
        print(f"error: cannot read the request ({exc.strerror})", file=sys.stderr)
        return 1
    except (ValueError, RecursionError):  # bad UTF-8, bad JSON, huge numbers, very deep nesting
        response = assess(None, Deps(model=NullClient(), db_path=None, today=_today(args.today)), invalid_json=True)
        print(json.dumps(response, indent=2))
        return 2
    try:
        model = NullClient() if args.no_model else OllamaClient(args.ollama_url)
        embedder = None if args.no_model or not args.embed else OllamaEmbedder(args.ollama_url)
    except UnsafeHostError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not Path(args.db).is_file():
        print(f"warning: no database at {args.db}; run `build`. No checklists will be shown.", file=sys.stderr)
    deps = Deps(model=model, db_path=args.db, today=_today(args.today), embedder=embedder,
                explanation_enabled=config.EXPLANATION_ENABLED and not args.no_explanation)
    response = assess(raw, deps)
    print(json.dumps(response, indent=2, ensure_ascii=False))
    return 2 if response["errors"] else 0


def _review(args) -> int:
    today = _today(args.today)
    if args.action == "show":
        print(json.dumps(store.show_record(args.data, args.record_id, today), indent=2, default=str))
        return 0
    digest = store.approve_record(args.data, args.record_id, args.reviewer, today)
    print(f"approved {args.record_id} (hash {digest}); rebuild with `build` to use it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
