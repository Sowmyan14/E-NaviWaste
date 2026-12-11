"""Task 3: build with nothing reviewed, and the review gate (edited, expired, self-reviewed are hidden)."""
import sqlite3
from pathlib import Path

import pytest

from ewaste_rag import store
from ewaste_rag.profiles import is_visible, record_hash, review_status

import fixture_data as fx
from fixture_data import TODAY

REPO_DATA = Path(__file__).resolve().parent.parent / "data"


def test_real_seed_data_is_all_hidden_before_its_review_dates(tmp_path):
    """At the fixture date (before every real review) nothing is shown, and for the right reason."""
    data = store.load_data_dir(REPO_DATA)
    statuses = {review_status({k: v for k, v in r.items() if k != "_file"}, TODAY)
                for key in ("categories", "links", "scenarios", "profiles", "passages") for r in data[key]}
    assert statuses <= {"not reviewed", "review date is in the future"}
    counts = store.build(REPO_DATA, tmp_path / "x.db", TODAY)
    assert counts["records_visible"] == 0 and counts["records_total"] > 50
    content = store.load_content(tmp_path / "x.db", TODAY)
    assert content.synonym_map() == {} and content.profile("phone_tablet") is None
    assert content.scenarios_for("phone_tablet") == []
    assert content.descriptions()["router"] == "Home network routers"  # descriptions need no review


def test_seed_synonyms_and_sources_are_consistent():
    data = store.load_data_dir(REPO_DATA)
    store.validate_data(data)
    assert {s["source_id"] for s in data["sources"]} >= {"ncsc_second_hand", "epa_battery", "apple_lock"}
    assert {r["category"] for r in data["categories"]} == set(__import__("ewaste_rag.config").config.CATEGORY_IDS)


def test_reviewed_fixture_is_visible(tmp_path):
    _, db = fx.build_db(tmp_path)
    content = store.load_content(db, TODAY)
    assert content.synonym_map()["mobile phone"] == "phone_tablet"
    assert content.profile("phone_tablet") is not None


def test_c03_edited_after_approval_is_hidden(tmp_path):
    recs = fx.review_all(fx.records())
    recs["profiles"][2]["items"][0]["text"] = "FAKE edited after review"
    _, db = fx.build_db(tmp_path, recs)
    content = store.load_content(db, TODAY)
    assert content.profile("phone_tablet") is None
    assert review_status(content.profiles["phone_tablet"], TODAY) == "edited after review"


def test_c04_expiry_boundary(tmp_path):
    record = fx.review(fx.records()["profiles"][2], age_days=90)
    assert is_visible("profile", record, TODAY)
    record = fx.review(fx.records()["profiles"][2], age_days=91)
    assert review_status(record, TODAY) == "review expired"


def test_c05_author_equals_reviewer_is_hidden():
    record = fx.review(fx.records()["profiles"][2], reviewer=fx.AUTHOR.upper())
    assert review_status(record, TODAY) == "author and reviewer are the same"


def test_missing_author_future_date_and_missing_content_are_hidden():
    record = fx.review(fx.records()["links"][0])
    record["author"] = None
    assert review_status(record, TODAY) == "no author"
    future = fx.review(fx.records()["links"][0], age_days=-3)
    assert review_status(future, TODAY) == "review date is in the future"
    no_url = fx.review(fx.records()["links"][1])  # fixture link with url null
    assert review_status(no_url, TODAY) == "ok" and not is_visible("link", no_url, TODAY)
    no_text = fx.review({"id": "passage.x", "source_id": "ncsc_second_hand", "categories": ["general"], "text": None,
                         "author": fx.AUTHOR, "review": None})
    assert not is_visible("passage", no_text, TODAY)


def test_source_item_without_source_id_is_dropped_but_design_item_kept(tmp_path):
    _, db = fx.build_db(tmp_path)
    content = store.load_content(db, TODAY)
    phone_ids = {i["id"] for i in content.profile("phone_tablet")["items"]}
    assert "phone-nosource" not in phone_ids and "phone-erase" in phone_ids
    assert "general-design" in {i["id"] for i in content.profile("_general")["items"]}


def test_expired_content_hidden_at_read_time(tmp_path):
    _, db = fx.build_db(tmp_path)
    later = TODAY.replace(month=12, day=31)  # 33 days: still fine
    assert store.load_content(db, later).profile("phone_tablet") is not None
    much_later = TODAY.replace(year=2027, month=3, day=1)
    assert store.load_content(db, much_later).profile("phone_tablet") is None


def test_build_fails_when_synonym_in_two_categories(tmp_path):
    recs = fx.records()
    recs["categories"][1]["synonyms"].append("Phone")
    with pytest.raises(store.BuildError, match="two categories"):
        fx.build_db(tmp_path, recs)


def test_build_fails_for_passage_from_link_only_source(tmp_path):
    recs = fx.records()
    recs["passages"][0]["source_id"] = "vendor_apple"
    with pytest.raises(store.BuildError, match="does not allow indexing"):
        fx.build_db(tmp_path, recs)


def test_build_fails_for_unknown_source_in_item(tmp_path):
    recs = fx.records()
    recs["profiles"][2]["items"][0]["source_ids"] = ["not_a_source"]
    with pytest.raises(store.BuildError, match="unknown source"):
        fx.build_db(tmp_path, recs)


def test_fts_indexes_only_visible_passages(tmp_path):
    recs = fx.review_all(fx.records(), skip=("passage.backup",))
    _, db = fx.build_db(tmp_path, recs)
    con = sqlite3.connect(db)
    assert {r[0] for r in con.execute("SELECT passage_id FROM passages_fts")} == {"passage.battery", "passage.fridge"}


def test_rebuild_keeps_audit_and_unmatched(tmp_path):
    data_dir, db = fx.build_db(tmp_path)
    store.record_audit(db, "r1", "obj-1", "guidance", None, ["passage.battery"], {"checklists": "h"})
    store.record_unmatched(db, "widget")
    store.record_unmatched(db, "widget")
    store.build(data_dir, db, TODAY)
    con = sqlite3.connect(db)
    assert con.execute("SELECT count(*) FROM audit").fetchone()[0] == 1
    assert con.execute("SELECT count FROM unmatched_labels WHERE label='widget'").fetchone()[0] == 2


def test_approve_writes_review_into_yaml_and_makes_record_visible(tmp_path):
    recs = fx.records()  # nothing reviewed
    data_dir, db = fx.build_db(tmp_path, recs)
    for record_id in ("profile.phone_tablet", "link.apple.phone_tablet", "scenario.03", "category.phone_tablet"):
        store.approve_record(data_dir, record_id, "A Reviewer", TODAY)
    store.build(data_dir, db, TODAY)
    content = store.load_content(db, TODAY)
    assert content.profile("phone_tablet") is not None
    assert content.maker_link("apple", "phone_tablet")["url"].startswith("https://example.invalid")
    assert [s["id"] for s in content.scenarios_for("phone_tablet")] == ["scenario.03"]
    assert content.synonym_map()["tablet"] == "phone_tablet"
    # other records in the same multi-record files stay unreviewed
    assert content.maker_link("apple", "router") is None
    assert not store.show_record(data_dir, "scenario.04", TODAY)["status"] == "ok"


def test_approve_rejects_missing_author_and_same_person(tmp_path):
    recs = fx.records()
    recs["links"][0]["author"] = None
    data_dir, _ = fx.build_db(tmp_path, recs)
    with pytest.raises(store.BuildError, match="no author"):
        store.approve_record(data_dir, "link.apple.phone_tablet", "Someone", TODAY)
    with pytest.raises(store.BuildError, match="different person"):
        store.approve_record(data_dir, "profile.router", fx.AUTHOR, TODAY)
    with pytest.raises(store.BuildError, match="no record"):
        store.approve_record(data_dir, "profile.nope", "Someone", TODAY)


def test_approve_on_real_seed_style_file_edits_only_review_line(tmp_path):
    data_dir = tmp_path / "data"
    import shutil
    shutil.copytree(REPO_DATA, data_dir)
    path = data_dir / "profiles" / "router.yaml"
    path.write_text(path.read_text().replace("author: null", "author: someone-else"))
    before = path.read_text().splitlines()
    store.approve_record(data_dir, "profile.router", "Reviewer Person", TODAY)
    after = path.read_text().splitlines()
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert len(before) == len(after) and len(changed) == 1 and changed[0][0].startswith("review:")
    shown = store.show_record(data_dir, "profile.router", TODAY)
    assert shown["status"] == "ok" and shown["hash"] == record_hash(shown["record"])


def test_check_links_reports_ok_moved_error_and_robots(tmp_path):
    """The checker makes one request per URL, reports moved pages and honors robots.txt."""
    import http.server
    import sys
    import threading

    sys.path.insert(0, str(REPO_DATA.parent / "tools"))
    import check_links

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            routes = {"/ok": (200, None), "/moved": (301, "/ok"), "/gone": (404, None)}
            if self.path == "/robots.txt":
                body = b"User-agent: *\nDisallow: /private\n"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)
                return
            code, location = routes.get(self.path, (404, None))
            self.send_response(code)
            if location:
                self.send_header("Location", location)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    robots: dict = {}
    try:
        assert check_links.check(base + "/ok", robots).startswith("OK")
        assert check_links.check(base + "/moved", robots).startswith("MOVED")
        assert check_links.check(base + "/gone", robots).startswith("ERROR (404)")
        assert check_links.check(base + "/private/x", robots).startswith("MANUAL")
    finally:
        server.shutdown()
    urls = check_links.collect_urls(REPO_DATA)
    assert ("epa_battery", "https://epa.gov/recycle/frequent-questions-lithium-ion-batteries") in urls
    assert not any(url.startswith("https://example") for _, url in urls)


def test_check_links_requests_a_shared_url_once(capsys):
    import sys
    sys.path.insert(0, str(REPO_DATA.parent / "tools"))
    import check_links
    check_links.main(["--data", str(REPO_DATA), "--list"])
    lines = capsys.readouterr().out.splitlines()
    listed = [line.split("\t")[1] for line in lines]
    assert len(listed) == len(set(listed)) == len({url for _, url in check_links.collect_urls(REPO_DATA)})
    assert any("vendor_google" in line and "link.google.phone_tablet" in line for line in lines)


def test_template_is_not_loaded_as_a_record():
    assert "passage.example" not in {p["id"] for p in store.load_data_dir(REPO_DATA)["passages"]}


def test_expiring_soon_lists_records_inside_the_window(tmp_path):
    from datetime import timedelta
    from ewaste_rag import config
    data_dir, _ = fx.build_db(tmp_path)
    assert store.expiring_soon(data_dir, TODAY) == []  # just reviewed
    late = TODAY + timedelta(days=config.REVIEW_DAYS - 10)
    soon = store.expiring_soon(data_dir, late)
    assert soon and all(0 <= (last - late).days <= config.EXPIRY_WARN_DAYS for _, last in soon)
    assert store.expiring_soon(data_dir, TODAY + timedelta(days=config.REVIEW_DAYS + 1)) == []  # already hidden


def test_drafted_real_passages_have_a_review_date(tmp_path):
    data = store.load_data_dir(REPO_DATA)
    drafted = [p for p in data["passages"] if p.get("text")]
    assert len(drafted) >= 7
    for passage in drafted:
        review = passage["review"]
        assert passage["author"] == "Sowmyan14" and review is not None
        if isinstance(review, dict):  # written by `review approve`
            assert review.get("reviewed_on") is not None
        else:  # a bare date is not an approval, so the passage stays hidden
            assert review_status(passage, TODAY) == "not reviewed"
        assert 50 <= len(passage["text"].split()) <= 300
    if not any(isinstance(p["review"], dict) for p in drafted):
        assert store.build(REPO_DATA, tmp_path / "x.db", TODAY)["passages_indexed"] == 0


def test_real_seed_reviews_all_match_their_records_after_the_last_review():
    """Every reviewed seed record is visible the day after the latest review: none was edited after approval.

    The fixture TODAY is before the real review dates, so the test above cannot catch an edit made after review.
    """
    from datetime import date, timedelta
    data = store.load_data_dir(REPO_DATA)
    records = [{k: v for k, v in r.items() if k != "_file"}
               for key in ("categories", "links", "scenarios", "profiles", "passages") for r in data[key]]
    reviewed = [r for r in records if isinstance(r.get("review"), dict)]
    day_after = max(date.fromisoformat(str(r["review"]["reviewed_on"])) for r in reviewed) + timedelta(days=1)
    problems = {r["id"]: review_status(r, day_after) for r in reviewed if review_status(r, day_after) != "ok"}
    assert problems == {}


def test_failed_embedding_leaves_the_existing_database_intact(tmp_path):
    from ewaste_rag.ollama_client import ModelUnavailable
    from fakes import FakeEmbedder
    _, db = fx.build_db(tmp_path)
    before = store.load_content(db, TODAY)
    with pytest.raises(ModelUnavailable):
        store.build(tmp_path / "data", db, TODAY, embedder=FakeEmbedder(fail=True))
    after = store.load_content(db, TODAY)
    assert after.visible_hashes() == before.visible_hashes() and after.visible_hashes()
    assert sqlite3.connect(db).execute("SELECT count(*) FROM passages_fts").fetchone()[0] > 0


def test_cli_build_embed_failure_is_a_clean_error(tmp_path, monkeypatch, capsys):
    from ewaste_rag import __main__ as cli
    from ewaste_rag import ollama_client
    from fakes import FakeEmbedder
    data_dir, db = fx.build_db(tmp_path)
    monkeypatch.setattr(ollama_client, "OllamaEmbedder", lambda url: FakeEmbedder(fail=True))
    code = cli.main(["build", "--data", str(data_dir), "--db", str(db), "--embed"])
    assert code == 1 and "database was not changed" in capsys.readouterr().err
    assert store.load_content(db, TODAY).visible_hashes()
