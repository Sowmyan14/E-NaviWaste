import sqlite3

from ewaste_rag import config


def test_fts5_available():
    con = sqlite3.connect(":memory:")
    con.execute("create virtual table t using fts5(a)")


def test_category_ids_unique():
    assert len(set(config.CATEGORY_IDS)) == len(config.CATEGORY_IDS) == 15
