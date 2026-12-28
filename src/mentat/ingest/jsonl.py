"""Generic UTF-8 JSONL snapshot importer for external sources (Notion, Slack, PRs, etc.)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3

from ..store import upsert_doc

RESERVED_SOURCES = frozenset({
    "claude-chat",
    "codex-chat",
    "codex-summary",
    "cursor-chat",
    "grok-chat",
    "memory",
})
SOURCE_NAME_RE = re.compile(r"[\w.-]{1,96}")


def ingest_jsonl_snapshot(db: sqlite3.Connection, owner: str, path: Path) -> None:
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                fields = ("source", "source_id", "title", "text", "url")
                if (
                    not all(isinstance(obj.get(k), str) for k in fields)
                    or not obj["source_id"]
                    or not SOURCE_NAME_RE.fullmatch(obj["source"])
                ):
                    raise ValueError("invalid source, source_id, or text field")
                if obj["source"] in RESERVED_SOURCES or obj["source"].startswith("git-"):
                    raise ValueError(f"reserved source name: {obj['source']}")
                upsert_doc(
                    db,
                    owner,
                    obj["source"],
                    obj["source_id"],
                    obj["title"],
                    obj["text"],
                    obj["url"],
                    obj["updated_at"],
                )
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"invalid JSONL record at {path.name}:{line_no} ({type(exc).__name__})") from exc
