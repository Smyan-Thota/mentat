"""Curated Markdown memory and Codex rollout summary ingestion."""
from __future__ import annotations

from pathlib import Path
import re
import sqlite3

from ..store import upsert_doc

FRONTMATTER_RE = re.compile(r"\A---\s*\n[\s\S]*?\n---\s*\n")
HEADING_RE = re.compile(r"^#{1,3}\s+(.+)", re.M)
THREAD_RE = re.compile(r"^thread_id:\s*([\w-]+)", re.M)
UPDATED_RE = re.compile(r"^updated_at:\s*(\S+)", re.M)


def ingest_memory_markdown(db: sqlite3.Connection, owner: str, path: Path) -> None:
    body = path.read_text(encoding="utf-8", errors="replace").strip()
    if not body:
        return
    body = FRONTMATTER_RE.sub("", body).strip()
    heading = HEADING_RE.search(body)
    title = heading.group(1).strip() if heading else path.stem
    upsert_doc(db, owner, "memory", str(path), title, body, path.as_uri(), path.stat().st_mtime)


def ingest_codex_summary(db: sqlite3.Connection, owner: str, path: Path) -> None:
    body = path.read_text(encoding="utf-8", errors="replace").strip()
    if not body:
        return
    thread = THREAD_RE.search(body)
    date = UPDATED_RE.search(body)
    heading = HEADING_RE.search(body)
    upsert_doc(
        db,
        owner,
        "codex-summary",
        path.stem,
        heading[1].strip() if heading else path.stem,
        body,
        f"codex://threads/{thread[1]}" if thread else path.as_uri(),
        date[1] if date else path.stat().st_mtime,
    )
