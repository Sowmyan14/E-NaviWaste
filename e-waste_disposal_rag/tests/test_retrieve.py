"""Q cases: keyword search, vector search with fake embeddings, fusion, expiry and category filters."""
from datetime import timedelta

import fixture_data as fx
from ewaste_rag import config, store
from ewaste_rag.retrieve import fuse, query_text, retrieve
from fakes import FakeEmbedder

TODAY = fx.TODAY


def ids(passages):
    return [p["id"] for p in passages]


def search(db, category, text, embedder=None, today=TODAY):
    return retrieve(db, store.load_content(db, today), category, text, embedder)


def test_q01_keyword_hit_in_top_four(db):
    assert ids(search(db, "phone_tablet", "my phone battery is swollen"))[0] == "passage.battery"


def test_keyword_search_matches_word_forms_and_ignores_fts_syntax(db):
    assert ids(search(db, "phone_tablet", 'swelling batteries" OR AND NOT (*)'))[:1] == ["passage.battery"]
    assert search(db, "phone_tablet", "!!! ??? ...") == []


def test_category_filter_and_appliance_excludes_general(db):
    assert ids(search(db, "phone_tablet", "refrigerant refrigerator")) == []
    assert ids(search(db, "cooling_appliance", "refrigerant refrigerator")) == ["passage.fridge"]
    assert ids(search(db, "cooling_appliance", "back up photos")) == []  # general passages excluded
    assert "passage.backup" in ids(search(db, "router", "back up photos before erase"))


def test_q02_expired_at_query_time_is_not_returned(db):
    later = TODAY + timedelta(days=91)
    assert search(db, "phone_tablet", "swollen battery", today=later) == []
    assert ids(search(db, "phone_tablet", "swollen battery", today=TODAY + timedelta(days=90)))[:1] == ["passage.battery"]


def test_unreviewed_passage_is_not_indexed_or_returned(tmp_path):
    recs = fx.review_all(fx.records(), skip=("passage.battery",))
    _, db = fx.build_db(tmp_path, recs)
    assert ids(search(db, "phone_tablet", "swollen battery")) == []


def test_q03_nothing_matches(db):
    embedder = FakeEmbedder({"zzz": [0.0, 0.0, 1.0]})
    assert search(db, "phone_tablet", "zzz qqq", embedder) == []


def _vector_db(tmp_path):
    embedder = FakeEmbedder({"swollen": [1.0, 0.0, 0.0], "puffed": [1.0, 0.0, 0.0], "backing up": [0.0, 1.0, 0.0]})
    _, db = fx.build_db(tmp_path, embedder=embedder)
    return db, embedder


def test_vector_hit_without_keyword_overlap(tmp_path):
    db, embedder = _vector_db(tmp_path)
    assert ids(search(db, "phone_tablet", "puffed cell", embedder)) == ["passage.battery"]
    assert embedder.seen[-1] == "search_query: puffed cell"
    assert all(t.startswith("search_document: ") for t in embedder.seen[:-1])


def test_vector_below_threshold_is_dropped(tmp_path):
    db, embedder = _vector_db(tmp_path)
    embedder.table["orthogonal"] = [0.0, 0.0, 1.0]
    assert search(db, "phone_tablet", "orthogonal", embedder) == []


def test_failed_embedding_means_no_passages(tmp_path):
    db, _ = _vector_db(tmp_path)
    assert search(db, "phone_tablet", "swollen battery", FakeEmbedder(fail=True)) == []


def test_embeddings_of_another_model_are_ignored(tmp_path):
    db, embedder = _vector_db(tmp_path)
    other = FakeEmbedder({"puffed": [1.0, 0.0, 0.0]})
    other.model = "different-model"
    assert search(db, "phone_tablet", "puffed cell", other) == []


def test_fusion_scores_ties_and_limit():
    assert fuse(["a", "b", "c"], ["c", "a"])[:2] == ["a", "c"]  # a: 1/61+1/62, c: 1/63+1/61
    assert fuse(["b"], ["a"]) == ["a", "b"]  # equal score, ID breaks the tie
    assert len(fuse([f"p{i}" for i in range(10)], [f"q{i}" for i in range(10)])) == config.KEEP == 4


def test_query_text():
    assert query_text("how do I wipe it", "Mobile phones", "sell") == "how do I wipe it"
    assert query_text(None, "Mobile phones", "sell") == "Mobile phones prepare for sell"
    assert query_text(None, "Mobile phones", None) == "Mobile phones prepare for recycle"


def test_no_database_returns_nothing(tmp_path):
    assert retrieve(None, store.load_content(None, TODAY), "router", "battery") == []
    assert retrieve(tmp_path / "none.db", store.load_content(None, TODAY), "router", "battery") == []
