"""État actif et index lexical persistant (SQLite FTS5)."""
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "index.sqlite3"


@contextmanager
def connect(db_path=None):
    conn = sqlite3.connect(db_path or DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS active_index (
        singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
        collection TEXT NOT NULL, filename TEXT NOT NULL,
        embedding_model TEXT NOT NULL, passage_count INTEGER NOT NULL
    )""")
    conn.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
        collection UNINDEXED, passage_id UNINDEXED, filename UNINDEXED,
        page UNINDEXED, passage, tokenize='porter unicode61'
    )""")


def activate(collection, rows, embedding_model, db_path=None):
    """Ne change l'index actif qu'après une indexation complètement réussie."""
    with connect(db_path) as conn:
        initialize(conn)
        conn.executemany(
            "INSERT INTO passages_fts(collection, passage_id, filename, page, passage) VALUES (?, ?, ?, ?, ?)",
            [(collection, i, name, page, text) for i, (name, page, text) in enumerate(rows, 1)],
        )
        conn.execute("""INSERT OR REPLACE INTO active_index
            (singleton, collection, filename, embedding_model, passage_count)
            VALUES (1, ?, ?, ?, ?)""",
            (collection, rows[0][0], embedding_model, len(rows)))


def get_active(db_path=None):
    with connect(db_path) as conn:
        initialize(conn)
        row = conn.execute("SELECT collection, filename, embedding_model, passage_count FROM active_index WHERE singleton=1").fetchone()
        return dict(row) if row else None


def keyword_search(collection, question, limit=20, db_path=None):
    stop = {"a", "an", "the", "is", "are", "was", "were", "and", "or",
            "of", "for", "to", "in", "on", "it", "this", "that", "does",
            "do", "did", "how", "why", "what", "which", "my", "with", "by"}
    terms = list(dict.fromkeys(re.findall(r"[\w]+", question.lower())))
    terms = [t for t in terms if t not in stop][:30]
    if not terms:
        return []
    # Les mots sont cités pour éviter d'interpréter des opérateurs FTS.
    query = " OR ".join('"' + t + '"' for t in terms)
    with connect(db_path) as conn:
        initialize(conn)
        rows = conn.execute("""SELECT passage_id, filename, page, passage
            FROM passages_fts WHERE passages_fts MATCH ? AND collection = ?
            ORDER BY bm25(passages_fts), CAST(passage_id AS INTEGER) LIMIT ?""",
            (query, collection, limit)).fetchall()
    return [{"id": int(r["passage_id"]), "filename": r["filename"],
             "page": int(r["page"]), "excerpt": r["passage"]} for r in rows]
