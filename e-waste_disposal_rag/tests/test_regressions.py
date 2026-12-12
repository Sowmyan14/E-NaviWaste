"""One regression test per high and medium bug found in the December 2026 review."""
from __future__ import annotations

import base64
import http.client
import io
import sqlite3
import sys
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

import fixture_data as fx
from ewaste_rag import __main__ as cli
from ewaste_rag import config, images, ollama_client, profiles, retrieve, store
from ewaste_rag.checks import blocked_reason
from ewaste_rag.mapping import map_label
from ewaste_rag.screening import contains_private_data
from fakes import FakeModel
from helpers import base_request, make_image_b64, obj_with

REPO_DATA = Path(__file__).resolve().parent.parent / "data"
SEED_DATE = date(2026, 12, 11)  # every seed review is valid on this day


@pytest.fixture(scope="module")
def seed(tmp_path_factory):
    db = tmp_path_factory.mktemp("seed") / "seed.db"
    store.build(REPO_DATA, db, SEED_DATE)
    return db, store.load_content(db, SEED_DATE)


def _ids(content, category, **kwargs):
    return [i["id"] for i in profiles.select_checklist(content, category, {}, False, **kwargs)[1]]


# H1
@pytest.mark.parametrize("category", ["router", "home_printer", "tv_streaming", "smartwatch", "other"])
def test_phone_passage_is_only_retrieved_for_phones(seed, category):
    db, content = seed
    text = "keep a copy of personal data before getting rid of a phone and erase it"
    found = [p["id"] for p in retrieve.retrieve(db, content, category, text)]
    assert found and "passage.ncsc_second_hand.prepare" not in found
    phone = [p["id"] for p in retrieve.retrieve(db, content, "phone_tablet", text)]
    assert "passage.ncsc_second_hand.prepare" in phone


# H2
@pytest.mark.parametrize("category,after_reset", [("appliance", "appliance-unplug"),
                                                  ("tv_streaming", "tv_streaming-wires"),
                                                  ("cooling_appliance", "cooling_appliance-door"),
                                                  ("home_printer", "home_printer-ink")])
def test_device_is_reset_before_it_is_unplugged_or_stripped(seed, category, after_reset):
    items = profiles.select_checklist(seed[1], category, {}, False)[1]
    ids = [i["id"] for i in items]
    assert max(n for n, i in enumerate(items) if i["type"] == "erase") < ids.index(after_reset)


def test_encryption_check_stays_before_the_reset(seed):
    ids = _ids(seed[1], "computer")
    assert ids.index("computer-encryption") < ids.index("computer-reset")


# H3
def test_escalation_with_a_maker_link_keeps_backup_and_account_steps(run):
    result = run(obj_with(base_request(), intent={"data_sensitivity": "high"}))["results"][0]
    types = {i["id"] for i in result["checklist"]}
    assert result["maker_link"] and {"common-backup", "common-signout", "phone-lock"} <= types
    assert "phone-erase" not in types


# H4
@pytest.mark.parametrize("error", [sqlite3.OperationalError("database is locked"),
                                   sqlite3.DatabaseError("file is not a database")])
def test_a_failed_audit_write_keeps_the_battery_escalation(run, db, monkeypatch, error):
    real = store._connect

    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def executescript(self, sql):
            raise error

        def close(self):
            pass

    calls = []
    def connect(path):
        calls.append(path)
        return real(path) if len(calls) == 1 else Broken()  # the first call loads the content

    monkeypatch.setattr(store, "_connect", connect)
    result = run(obj_with(base_request(), state={"battery": "swollen_or_damaged"}))["results"][0]
    assert result["escalation"]["destination"] == "battery_handling" and len(calls) > 1


# M1
def test_a_failed_build_keeps_the_previous_content(tmp_path, monkeypatch):
    data_dir, db = fx.build_db(tmp_path)
    before = store.load_content(db, fx.TODAY).visible_hashes()
    monkeypatch.setattr(store, "_dump", lambda record: {"not": "storable"})  # fails on the first insert of it
    with pytest.raises(store.BuildError, match="not changed"):
        store.build(data_dir, db, fx.TODAY)
    assert before and store.load_content(db, fx.TODAY).visible_hashes() == before


def test_two_profiles_for_one_category_are_refused(tmp_path):
    data_dir, db = fx.build_db(tmp_path)
    copy = (data_dir / "profiles" / "router.yaml").read_text().replace("profile.router", "profile.router2")
    (data_dir / "profiles" / "router2.yaml").write_text(copy)
    with pytest.raises(store.BuildError, match="more than one record for router"):
        store.build(data_dir, db, fx.TODAY)


# M2
def test_a_missing_data_directory_leaves_the_database_alone(tmp_path):
    _, db = fx.build_db(tmp_path)
    before = db.read_bytes()
    with pytest.raises(store.BuildError, match="not a data directory"):
        store.build(tmp_path / "does-not-exist", db, fx.TODAY)
    assert db.read_bytes() == before


def test_default_paths_do_not_depend_on_the_working_directory(tmp_path, caplog):
    assert Path(config.DEFAULT_DB).is_absolute() and Path(config.DEFAULT_DATA_DIR).is_dir()
    store.load_content(tmp_path / "none.db", fx.TODAY)
    assert "no database" in caplog.text


# M3, M4
def test_exif_rotation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees to display
    decoded = images.decode_image(make_image_b64(size=(200, 150), exif=exif.tobytes()))
    assert decoded.size == (150, 200)


def test_mpo_photo_is_accepted():
    out = io.BytesIO()
    Image.new("RGB", (200, 150)).save(out, format="MPO", save_all=True, append_images=[Image.new("RGB", (200, 150))])
    with Image.open(io.BytesIO(out.getvalue())) as check:
        assert check.format == "MPO"
    assert images.decode_image(base64.b64encode(out.getvalue()).decode()).size == (200, 150)


# M5
@pytest.mark.parametrize("text", [
    "Puncture the battery before disposal", "Burn batteries to destroy the data", "The drive should be drilled",
    "Put the swollen battery in household trash", "The data is securely erased and completely safe",
    "Visit free-wipe-tool.com"])
def test_unsafe_wording_is_blocked(text):
    assert blocked_reason(text)


@pytest.mark.parametrize("text", [
    "Keep lithium batteries out of household trash and curbside recycling.",
    "Damaged batteries should never be placed in the trash.", "Don't throw it in the garbage.",
    "A determined expert may still recover some data.", "Back up files, e.g. photos and documents."])
def test_safe_wording_is_not_blocked(text):
    assert blocked_reason(text) is None


# M6
@pytest.mark.parametrize("body", [b"[]", b'"text"', b'{"message": "x"}', http.client.IncompleteRead(b"{")])
def test_malformed_model_reply_is_reported_as_unavailable(monkeypatch, body):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            if isinstance(body, Exception):
                raise body
            return body

    monkeypatch.setattr(ollama_client._OPENER, "open", lambda *args, **kwargs: Response())
    with pytest.raises(ollama_client.ModelUnavailable):
        ollama_client.OllamaClient().chat("s", "u", [], {})


# M7
def test_common_items_fit_the_category(seed):
    content = seed[1]
    for category in ("phone_tablet", "computer", "router", "home_printer", "tv_streaming"):
        assert "common-remove-cards" not in _ids(content, category), category
    assert not {"common-remove-cards", "common-battery", "common-sign-out"} & set(_ids(content, "bare_storage"))
    assert "common-battery" in _ids(content, "router")


# M8
@pytest.mark.parametrize("label", ["vape", "E-Cigarette", "power bank"])
def test_battery_devices_are_never_sent_to_the_model(label):
    model = FakeModel({"category": "not_electronic"})
    mapping = map_label("obj-1", label, None, {}, {}, model, [])
    assert mapping.category == "other" and not model.calls


# Low severity
def test_chromebook_is_a_computer_only_while_the_computer_synonyms_are_reviewed(seed, tmp_path):
    assert seed[1].synonym_map()["chromebook"] == "computer"
    recs = fx.review_all(fx.records(), skip=("category.computer",))
    _, db = fx.build_db(tmp_path, recs)
    assert "chromebook" not in store.load_content(db, fx.TODAY).synonym_map()


@pytest.mark.parametrize("payload", [
    b'{"objects": [%s]}' % (b"1" * 5000), b"[" * 100_000, b"\xff\xfe not utf-8"],
    ids=["huge-number", "deep-nesting", "not-utf8"])
def test_bad_request_file_gets_an_error_response(tmp_path, capsys, payload):
    path = tmp_path / "request.json"
    path.write_bytes(payload)
    assert cli.main(["assess", str(path), "--db", str(tmp_path / "none.db"), "--no-model"]) == 2
    assert '"invalid_json"' in capsys.readouterr().out


def test_missing_request_file_and_bad_date_are_clean_errors(tmp_path, capsys):
    assert cli.main(["assess", str(tmp_path / "none.json")]) == 1
    assert "cannot read the request" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["assess", "-", "--today", "12/11/2026"])
    assert "--today" in capsys.readouterr().err


def test_huge_confidence_is_an_invalid_field(run):
    request = base_request()
    request["objects"][0]["classification"]["confidence"] = 10**400
    errors = run(request)["results"][0]["errors"]
    assert [e["field"] for e in errors] == ["classification.confidence"]


@pytest.mark.parametrize("text", ["356938.035643.809", "35/693803/564380/9"])
def test_punctuated_imei_is_screened(text):
    assert contains_private_data(text)


def test_private_data_in_an_unknown_key_is_not_echoed(run):
    response = run(base_request(**{"356938035643809": 1}))
    assert "356938035643809" not in str(response)


def test_redirected_robots_file_is_followed():
    import http.server
    import threading
    sys.path.insert(0, str(REPO_DATA.parent / "tools"))
    import check_links

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(301 if self.path == "/robots.txt" else 200)
            if self.path == "/robots.txt":
                self.send_header("Location", "/moved-robots.txt")
            self.end_headers()
            if self.path == "/moved-robots.txt":
                self.wfile.write(b"User-agent: *\nDisallow: /private\n")

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base, robots = f"http://127.0.0.1:{server.server_port}", {}
    try:
        assert check_links.check(base + "/page", robots).startswith("OK")
        assert check_links.check(base + "/private/x", robots).startswith("MANUAL")
    finally:
        server.shutdown()
        server.server_close()
