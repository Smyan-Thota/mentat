"""SQLite WAL storage with FTS5 Porter full-text index and vector triggers."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from .redact import redact

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repositories(
  source TEXT PRIMARY KEY,
  path TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inventory(
  owner TEXT PRIMARY KEY,
  stamp TEXT
);
CREATE TABLE IF NOT EXISTS docs(
  id INTEGER PRIMARY KEY,
  owner TEXT NOT NULL,
  source TEXT NOT NULL,
  source_id TEXT NOT NULL,
  title TEXT NOT NULL,
  text TEXT NOT NULL,
  url TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(source, source_id)
);
CREATE INDEX IF NOT EXISTS docs_owner ON docs(owner);
CREATE INDEX IF NOT EXISTS docs_source_updated ON docs(source, updated_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS hits USING fts5(
  title,
  text,
  content='docs',
  content_rowid='id',
  tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS docs_insert AFTER INSERT ON docs BEGIN
  INSERT INTO hits(rowid, title, text) VALUES(new.id, new.title, new.text);
END;
CREATE TRIGGER IF NOT EXISTS docs_delete AFTER DELETE ON docs BEGIN
  INSERT INTO hits(hits, rowid, title, text) VALUES('delete', old.id, old.title, old.text);
END;
CREATE TRIGGER IF NOT EXISTS docs_update AFTER UPDATE ON docs BEGIN
  INSERT INTO hits(hits, rowid, title, text) VALUES('delete', old.id, old.title, old.text);
  INSERT INTO hits(rowid, title, text) VALUES(new.id, new.title, new.text);
END;

CREATE TABLE IF NOT EXISTS doc_vectors(
  doc_id INTEGER NOT NULL,
  chunk_idx INTEGER NOT NULL,
  digest TEXT NOT NULL,
  vec BLOB NOT NULL,
  PRIMARY KEY (doc_id, chunk_idx)
);
CREATE TRIGGER IF NOT EXISTS docs_vec_delete AFTER DELETE ON docs BEGIN
  DELETE FROM doc_vectors WHERE doc_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS docs_vec_update AFTER UPDATE OF title, text ON docs BEGIN
  DELETE FROM doc_vectors WHERE doc_id = old.id;
END;
"""


def normalize_timestamp(value: float | int | str) -> str:
    if isinstance(value, (float, int)):
        dt = datetime.fromtimestamp(value, timezone.utc)
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: Path, *, write: bool = False) -> sqlite3.Connection:
    """Open the SQLite database with restrictive permissions and WAL mode."""
    path = path.expanduser().absolute()
    if write:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"refusing symlinked database path: {path}")

    mode = "rwc" if write else "ro"
    conn = sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, timeout=60)
    conn.row_factory = sqlite3.Row
    if write:
        path.chmod(0o600)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA_SQL)
    return conn


def upsert_doc(
    db: sqlite3.Connection,
    owner: str,
    source: str,
    source_id: str,
    title: str,
    body: str,
    url: str,
    updated_at: float | int | str,
) -> None:
    """Redact and upsert a document only when its content actually changed."""
    clean_title = redact(title)
    clean_body = redact(body)
    if not (clean_title or clean_body):
        return
    db.execute(
        """
        INSERT INTO docs(owner, source, source_id, title, text, url, updated_at)
        VALUES(?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source, source_id) DO UPDATE SET
          owner=excluded.owner,
          title=excluded.title,
          text=excluded.text,
          url=excluded.url,
          updated_at=excluded.updated_at
        WHERE docs.owner!=excluded.owner
           OR docs.title!=excluded.title
           OR docs.text!=excluded.text
           OR docs.url!=excluded.url
           OR docs.updated_at!=excluded.updated_at
        """,
        (owner, source, source_id, clean_title, clean_body, redact(url), normalize_timestamp(updated_at)),
    )
