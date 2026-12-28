"""Native transcript parsers for Claude Code, Codex, Cursor, and Grok Build."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess

from ..redact import strip_harness_wrappers
from ..store import upsert_doc

UUID_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
USER_QUERY_RE = re.compile(r"<user_query>\s*([\s\S]*?)\s*</user_query>")
TIMESTAMP_RE = re.compile(
    r"<timestamp>\s*([^<>]+?)\s*\(UTC(?:([+-])(\d{1,2})(?::(\d{2}))?)?\)\s*</timestamp>"
)
CURSOR_WRAPPER_RE = re.compile(
    r"<(cursor_commands|manually_attached_skills|image_files|timestamp|"
    r"available_subagent_types|open_subagent_context|mcp_server_catalog|"
    r"dynamic_tool_catalog|system_reminder|think|thinking)\b[^>]*>.*?</\1>",
    re.S | re.I,
)
CLAUDE_INJECTED = (
    "<task-notification",
    "<command-",
    "<local-command-",
    "<bash-",
    "<artifact-",
    "<system-reminder",
    "<teammate-message",
    "<peer-message",
    "Caveat: The messages below were generated",
    "This session is being continued from a previous conversation",
)


def parse_wrapped_timestamp(text: str, fallback: float) -> float:
    match = TIMESTAMP_RE.search(text)
    if not match:
        return fallback
    date_part, sign, hours, minutes = match.groups()
    offset = timedelta(hours=int(hours or 0), minutes=int(minutes or 0))
    tz = timezone(-offset if sign == "-" else offset)
    for fmt in ("%A, %b %d, %Y, %I:%M %p", "%A, %B %d, %Y, %I:%M %p"):
        try:
            dt = datetime.strptime(date_part.strip(), fmt)
            return dt.replace(tzinfo=tz).timestamp()
        except ValueError:
            continue
    return fallback


@contextmanager
def _open_lines(path: Path):
    if path.suffix != ".zst":
        with path.open("rb") as stream:
            yield stream
        return
    if not shutil.which("zstd"):
        raise ValueError("zstd is required to index .jsonl.zst archived sessions")
    with subprocess.Popen(
        ["zstd", "-qdc", "--", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as proc:
        try:
            yield proc.stdout
        finally:
            if proc.stdout is not None:
                skipped = bool(proc.stdout.peek(1))
                if skipped:
                    proc.terminate()
                proc.stdout.close()
            else:
                skipped = False
            code = proc.wait()
            if code and not skipped:
                raise ValueError(f"zstd failed for {path.name} ({code})")


def load_codex_titles(codex_dir: Path) -> dict[str, str]:
    catalog = codex_dir / "state_5.sqlite"
    if not catalog.is_file():
        return {}
    try:
        with sqlite3.connect(f"{catalog.as_uri()}?mode=ro", uri=True, timeout=15) as conn:
            return {str(k): str(v) for k, v in conn.execute("SELECT id, title FROM threads") if v}
    except sqlite3.Error:
        return {}


def ingest_codex_transcript(
    db: sqlite3.Connection, owner: str, path: Path, titles: dict[str, str]
) -> None:
    match = UUID_RE.search(path.name)
    if not match:
        return
    thread = match.group()
    url = f"codex://threads/{thread}"
    chat_title = titles.get(thread, "")
    last_final = ""
    with _open_lines(path) as stream:
        for number, line in enumerate(stream, 1):
            head = line[:220]
            if b'"response_item"' not in head[:150] and b'"event_msg"' not in head[:150]:
                continue
            if b'"event_msg"' in head[:150] and b'"task_complete"' not in head:
                continue
            if b'"response_item"' in head[:150] and b'"message"' not in head:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith(b"\n"):
                    continue
                raise ValueError(f"invalid Codex record in {path.name}:{number}") from None
            payload = record.get("payload", {})
            rec_type = record.get("type")
            if rec_type == "event_msg":
                if payload.get("type") != "task_complete":
                    continue
                role, body = "assistant", payload.get("last_agent_message") or ""
                if not isinstance(body, str) or body == last_final:
                    continue
            elif rec_type == "response_item" and payload.get("type") == "message":
                role = payload.get("role")
                if role != "user" and not (
                    role == "assistant" and payload.get("phase") in ("final_answer", "commentary", None)
                ):
                    continue
                parts = [
                    item.get("text", "")
                    for item in payload.get("content", [])
                    if isinstance(item, dict) and item.get("type") in ("input_text", "output_text", "text")
                ]
                body = "\n".join(filter(None, (strip_harness_wrappers(p) for p in parts)))
            else:
                continue
            if not body.strip():
                continue
            if role == "user":
                last_final = ""
                if not chat_title:
                    chat_title = " ".join(body.split())[:90]
            else:
                last_final = body
            msg_id = payload.get("id") or f"line-{number}"
            upsert_doc(
                db,
                owner,
                "codex-chat",
                f"{thread}/{msg_id}",
                f"{chat_title or thread} [{role}]",
                body,
                url,
                record["timestamp"],
            )


def ingest_claude_transcript(db: sqlite3.Connection, owner: str, path: Path) -> None:
    if not UUID_RE.fullmatch(path.stem):
        return
    title = ""
    with path.open("rb") as stream:
        for index, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith(b"\n"):
                    continue
                raise ValueError(f"invalid Claude record in {path.name}:{index}") from None
            role = row.get("type")
            if role not in ("user", "assistant") or any(
                row.get(k)
                for k in ("isMeta", "isSidechain", "isCompactSummary", "isSynthetic", "sourceToolAssistantUUID")
            ):
                continue
            message = row.get("message") or {}
            if message.get("role") != role or not row.get("timestamp"):
                continue
            if role == "assistant" and message.get("stop_reason") not in ("end_turn", "stop_sequence"):
                continue
            content = message.get("content")
            if isinstance(content, str):
                parts = [content]
            elif isinstance(content, list):
                parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            else:
                continue
            if role == "user":
                parts = [
                    strip_harness_wrappers(t)
                    for t in parts
                    if t and not t.lstrip().startswith(CLAUDE_INJECTED)
                ]
            body = "\n".join(p for p in parts if p).strip()
            if not body:
                continue
            if not title and role == "user":
                title = " ".join(body.split())[:90]
            key = row.get("uuid") or f"line-{index}"
            upsert_doc(
                db,
                owner,
                "claude-chat",
                f"{path.stem}/{key}",
                f"{title or path.stem} [{role}]",
                body,
                f"{path.as_uri()}#L{index}",
                row["timestamp"],
            )


def ingest_grok_transcript(db: sqlite3.Connection, owner: str, path: Path) -> None:
    if not UUID_RE.fullmatch(path.stem):
        return
    last_ts = path.stat().st_mtime
    title = ""
    with path.open("rb") as stream:
        for index, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith(b"\n"):
                    continue
                raise ValueError(f"invalid Grok record in {path.name}:{index}") from None
            role = row.get("role")
            if role not in ("user", "assistant"):
                continue
            content = (row.get("message") or {}).get("content")
            if isinstance(content, str):
                parts = [content]
            elif isinstance(content, list):
                parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            else:
                continue
            raw_text = "\n".join(p for p in parts if p).strip()
            if not raw_text:
                continue
            if role == "user":
                last_ts = parse_wrapped_timestamp(raw_text, last_ts)
                query = USER_QUERY_RE.search(raw_text)
                body = query.group(1).strip() if query else strip_harness_wrappers(raw_text).strip()
                if not body or body.startswith("<system_notification"):
                    continue
                if not title:
                    title = " ".join(body.split())[:90]
            else:
                body = raw_text
            upsert_doc(
                db,
                owner,
                "grok-chat",
                f"{path.stem}/L{index}",
                f"{title or path.stem} [{role}]",
                body,
                f"{path.as_uri()}#L{index}",
                last_ts,
            )


def ingest_cursor_transcript(db: sqlite3.Connection, owner: str, path: Path) -> None:
    if path.parent.parent.name != "agent-transcripts" or path.stem != path.parent.name:
        return
    project = path.parents[2].name
    fallback = path.stat().st_mtime
    pending: dict | None = None
    answer = ""

    def emit(record: dict, reply: str) -> None:
        text = record["text"] + ("\n\nAssistant\n" + reply if reply else "")
        upsert_doc(
            db,
            owner,
            "cursor-chat",
            record["source_id"],
            record["title"],
            text,
            record["url"],
            record["updated_at"],
        )

    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if not line.endswith(b"\n"):
                    break
                raise ValueError(f"invalid Cursor record in {path.name}:{number}") from None
            role = row.get("role")
            parts = (row.get("message") or {}).get("content") or []
            if role == "user":
                raw = next(
                    (
                        b.get("text", "")
                        for b in parts
                        if isinstance(b, dict) and b.get("type") == "text" and USER_QUERY_RE.search(b.get("text", ""))
                    ),
                    "",
                )
                query = USER_QUERY_RE.search(raw)
                if pending is not None:
                    emit(pending, answer if query else "")
                pending, answer = None, ""
                if query:
                    prompt = CURSOR_WRAPPER_RE.sub("", query.group(1)).strip()
                    if not prompt:
                        continue
                    ts = parse_wrapped_timestamp(raw[: query.start()] + raw[query.end() :], fallback)
                    title = " ".join(prompt.split())[:96]
                    pending = {
                        "source_id": f"{project}/{path.stem}/{number}",
                        "title": title,
                        "text": "User\n" + prompt,
                        "url": path.as_uri(),
                        "updated_at": ts,
                    }
            elif role == "assistant" and pending is not None:
                answer = ""
                if parts and all(isinstance(b, dict) and b.get("type") == "text" for b in parts):
                    answer = "\n".join(
                        CURSOR_WRAPPER_RE.sub("", b.get("text", "")) for b in parts
                    ).strip()
            elif row.get("type") == "turn_ended" and pending is not None:
                if row.get("status") != "success":
                    answer = ""
                emit(pending, answer)
                pending, answer = None, ""
    if pending is not None:
        emit(pending, "")
