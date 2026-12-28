"""PR review feedback retrospective queue cross-referenced with agent transcripts."""
from __future__ import annotations

import datetime
import sqlite3

CHAT_SOURCES = (
    "claude-chat",
    "codex-chat",
    "cursor-chat",
    "grok-chat",
    "cursor-cli",
    "cursor-desktop",
    "claude-intermediate",
)


def build_retrospective(db: sqlite3.Connection, *, days: int = 7, limit: int = 8) -> list[dict]:
    start = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)).isoformat()
    rows = list(
        db.execute(
            """
            SELECT source, source_id, title, text, url, updated_at
            FROM docs
            WHERE source IN ('pr-inline', 'pr-discussion', 'pr-review') AND updated_at >= ?
            ORDER BY updated_at DESC, source_id
            """,
            (start,),
        )
    )

    items: list[dict] = []
    seen: set[str] = set()
    marks = ",".join("?" for _ in CHAT_SOURCES)

    for row in rows:
        pr_label = "/".join(row["source_id"].split("/")[:2])
        if pr_label in seen:
            continue
        if row["source"] == "pr-review" and len(row["text"].split()) <= 3:
            continue
        seen.add(pr_label)

        repo, _, number = pr_label.partition("#")
        related_chats: list[str] = []
        if repo and number:
            candidates = db.execute(
                f"""
                SELECT url FROM docs
                WHERE source IN ({marks})
                  AND (instr(text, ?) > 0 OR instr(text, ?) > 0 OR instr(text, ?) > 0)
                ORDER BY updated_at DESC
                LIMIT 2
                """,
                (*CHAT_SOURCES, f"{repo}/pull/{number}", f"{repo}#{number}", f"{repo}/pulls/{number}"),
            )
            related_chats = [c["url"] for c in candidates]

        items.append({
            "pr": pr_label,
            "date": row["updated_at"][:10],
            "title": row["title"],
            "url": row["url"],
            "excerpt": " ".join(row["text"].split())[:320],
            "related_chats": related_chats,
        })
        if len(items) >= limit:
            break

    return items
