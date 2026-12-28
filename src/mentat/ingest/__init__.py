"""Unified incremental refresh across transcripts, curated memory, Git repos, and JSONL snapshots."""
from __future__ import annotations

from pathlib import Path
import sqlite3
import sys

from ..config import MentatConfig
from .git_repo import ingest_git_repo, register_repo
from .jsonl import ingest_jsonl_snapshot
from .markdown import ingest_codex_summary, ingest_memory_markdown
from .transcripts import (
    UUID_RE,
    ingest_claude_transcript,
    ingest_codex_transcript,
    ingest_cursor_transcript,
    ingest_grok_transcript,
    load_codex_titles,
)

PARSER_VERSION = "1"


def discover_sources(cfg: MentatConfig, extra_jsonl: list[Path] | None = None) -> dict[Path, str]:
    paths: dict[Path, str] = {}

    for sub in ("sessions", "archived_sessions"):
        directory = cfg.codex_dir / sub
        if directory.is_dir():
            for p in directory.rglob("rollout-*.jsonl*"):
                if p.name.endswith((".jsonl", ".jsonl.zst")) and p.is_file() and not p.is_symlink():
                    paths[p] = "codex"

    summaries = cfg.codex_dir / "memories_v2/rollout_summaries"
    if summaries.is_dir():
        for p in summaries.glob("*.md"):
            if p.is_file() and not p.is_symlink():
                paths[p] = "summary"

    if cfg.claude_dir.is_dir():
        for p in cfg.claude_dir.glob("*/*.jsonl"):
            if UUID_RE.fullmatch(p.stem) and p.is_file() and not p.is_symlink():
                paths[p] = "claude"

    if cfg.cursor_dir.is_dir():
        for p in cfg.cursor_dir.glob("*/agent-transcripts/*/*.jsonl"):
            if p.parent.name == p.stem and UUID_RE.fullmatch(p.stem) and p.is_file() and not p.is_symlink():
                paths[p] = "cursor"

    grok_projects = cfg.grok_dir / "agent-host/projects"
    if grok_projects.is_dir():
        for p in grok_projects.glob("*/agent-transcripts/*/*.jsonl"):
            if "subagents" not in p.parts and UUID_RE.fullmatch(p.stem) and p.is_file() and not p.is_symlink():
                paths[p] = "grok"

    for base, pattern in cfg.default_memory_globs():
        if base.is_dir():
            for p in base.glob(pattern):
                if p.is_file() and not p.is_symlink() and p.name != "MEMORY.md":
                    paths[p] = "memory"

    imports = set(cfg.imports_dir.glob("*.jsonl")) if cfg.imports_dir.is_dir() else set()
    if extra_jsonl:
        imports.update(p.expanduser().absolute() for p in extra_jsonl)
    for p in imports:
        if p.is_file() and not p.is_symlink():
            paths[p] = "jsonl"

    return paths


def refresh_index(
    db: sqlite3.Connection,
    cfg: MentatConfig,
    *,
    extra_jsonl: list[Path] | None = None,
    extra_repos: list[tuple[str, Path]] | None = None,
) -> dict[str, int]:
    """Incrementally refresh all discovered local sources into SQLite."""
    titles = load_codex_titles(cfg.codex_dir)
    paths = discover_sources(cfg, extra_jsonl=extra_jsonl)

    for row in db.execute("SELECT owner FROM inventory WHERE owner LIKE 'jsonl:%'"):
        existing = Path(row[0][6:])
        if existing.is_file() and not existing.is_symlink():
            paths.setdefault(existing, "jsonl")

    active_owners = {f"{kind}:{path}" for path, kind in paths.items()}
    updated_files = 0
    updated_repos = 0

    db.execute("BEGIN IMMEDIATE")
    try:
        for (owner,) in db.execute("SELECT owner FROM inventory").fetchall():
            # Retain dialogue history even if a client later prunes its local transcript file.
            if owner.startswith(("codex:", "claude:", "cursor:", "grok:", "git:")):
                continue
            if owner not in active_owners:
                db.execute("DELETE FROM docs WHERE owner=?", (owner,))
                db.execute("DELETE FROM inventory WHERE owner=?", (owner,))

        for path, kind in sorted(paths.items()):
            owner = f"{kind}:{path}"
            stat = path.stat()
            stamp = f"{PARSER_VERSION}:{stat.st_mtime_ns}:{stat.st_size}"
            if db.execute("SELECT 1 FROM inventory WHERE owner=? AND stamp=?", (owner, stamp)).fetchone():
                continue
            db.execute("DELETE FROM docs WHERE owner=?", (owner,))
            if kind == "codex":
                ingest_codex_transcript(db, owner, path, titles)
            elif kind == "claude":
                ingest_claude_transcript(db, owner, path)
            elif kind == "cursor":
                ingest_cursor_transcript(db, owner, path)
            elif kind == "grok":
                ingest_grok_transcript(db, owner, path)
            elif kind == "memory":
                ingest_memory_markdown(db, owner, path)
            elif kind == "summary":
                ingest_codex_summary(db, owner, path)
            else:
                ingest_jsonl_snapshot(db, owner, path)
            db.execute("INSERT OR REPLACE INTO inventory VALUES(?, ?)", (owner, stamp))
            updated_files += 1

        if extra_repos:
            for name, repo_path in extra_repos:
                register_repo(db, name, repo_path)

        repos: dict[str, Path] = {f"git-{name}": path for name, path in cfg.repos.items()}
        for source, path_str in db.execute("SELECT source, path FROM repositories"):
            repos[source] = Path(path_str)

        for source, repo in repos.items():
            if repo.is_dir():
                if ingest_git_repo(db, source, repo):
                    updated_repos += 1
            else:
                print(f"Unavailable checkout, retaining prior snapshot: {repo}", file=sys.stderr)

        db.commit()
    except Exception:
        db.rollback()
        raise

    return {"updated_files": updated_files, "updated_repos": updated_repos, "total_sources": len(paths)}
