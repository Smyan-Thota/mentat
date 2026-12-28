"""Local Git commit indexing and offline origin/HEAD ancestry verification."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import sqlite3
import subprocess

from ..store import upsert_doc

GITHUB_REMOTE_RE = re.compile(
    r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+?)(?:\.git)?"
)


def _git(repo: Path, *args: str, timeout: float | None = None) -> bytes:
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        env=env,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    )


def register_repo(db: sqlite3.Connection, name: str, path: Path) -> tuple[str, Path]:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", name):
        raise ValueError(f"invalid repository name: {name}")
    source = f"git-{name}"
    resolved = path.expanduser().resolve()
    root = Path(_git(resolved, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    if resolved != root:
        raise ValueError(f"supply the top-level Git checkout for {source} (found {root})")
    db.execute("INSERT OR REPLACE INTO repositories(source, path) VALUES(?, ?)", (source, str(resolved)))
    return source, resolved


def ingest_git_repo(db: sqlite3.Connection, source: str, repo: Path) -> bool:
    """Index all reachable commits incrementally; returns True if updated."""
    heads = _git(repo, "for-each-ref", "--format=%(objectname)", "refs/heads", "refs/remotes", "refs/tags")
    head_sha = _git(repo, "rev-parse", "HEAD").strip()
    stamp = hashlib.sha256(heads + b"\n" + head_sha).hexdigest()
    owner = f"git:{source}"
    if db.execute("SELECT 1 FROM inventory WHERE owner=? AND stamp=?", (owner, stamp)).fetchone():
        return False

    remotes = _git(repo, "remote").decode().splitlines()
    origin = _git(repo, "remote", "get-url", "origin").decode().strip() if "origin" in remotes else ""
    remote_match = GITHUB_REMOTE_RE.fullmatch(origin)
    commit_prefix = f"https://github.com/{remote_match[1]}/commit/" if remote_match else ""

    history = _git(
        repo,
        "log",
        "--branches",
        "--remotes",
        "--tags",
        "HEAD",
        "-z",
        "--format=%H%x00%cI%x00%B",
        "--encoding=UTF-8",
    )
    raw_fields = history.decode("utf-8", "replace").rstrip("\x00")
    fields = raw_fields.split("\x00") if raw_fields else []
    if len(fields) % 3:
        raise ValueError(f"unexpected Git log format in {repo.name}")

    db.execute("CREATE TEMP TABLE IF NOT EXISTS reachable(sha TEXT PRIMARY KEY)")
    db.execute("DELETE FROM reachable")
    for i in range(0, len(fields), 3):
        sha, date, message = fields[i : i + 3]
        title, _, body = message.strip().partition("\n")
        url = (commit_prefix + sha) if commit_prefix else repo.as_uri()
        upsert_doc(db, owner, source, sha, title, body.strip(), url, date)
        db.execute("INSERT OR IGNORE INTO reachable VALUES(?)", (sha,))
    db.execute("DELETE FROM docs WHERE owner=? AND source_id NOT IN (SELECT sha FROM reachable)", (owner,))
    db.execute("INSERT OR REPLACE INTO inventory VALUES(?, ?)", (owner, stamp))
    return True


def annotate_git_ancestry(db: sqlite3.Connection, results: list[dict], extra_repos: dict[str, Path] | None = None) -> None:
    """Verify exact commit ancestry against local remote-tracking default refs without network access."""
    paths: dict[str, Path] = {}
    if extra_repos:
        for name, path in extra_repos.items():
            paths[name if name.startswith("git-") else f"git-{name}"] = path
    for source, path in db.execute("SELECT source, path FROM repositories"):
        paths[source] = Path(path)

    groups: dict[str, list[dict]] = {}
    for row in results:
        if row["source"].startswith("git-"):
            row["git_ancestry"] = "unknown (no local default ref or repository)"
            groups.setdefault(row["source"], []).append(row)

    for index, (source, rows) in enumerate(groups.items()):
        repo = paths.get(source)
        if index >= 16:
            for row in rows:
                row["git_ancestry"] = "unknown (repository lookup limit)"
            continue
        if repo is None or not repo.is_dir():
            continue
        try:
            ref = _git(repo, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD", timeout=4).decode().strip()
            if not ref.startswith("refs/remotes/origin/"):
                continue
            tip = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}", timeout=4).decode().strip()
            name = ref.removeprefix("refs/remotes/")
            history = _git(repo, "rev-list", "--max-count=250001", tip, timeout=4).decode().splitlines()
        except (OSError, subprocess.SubprocessError, UnicodeError):
            continue
        complete = len(history) <= 250000
        ancestors = set(history)
        for row in rows:
            if row["source_id"] in ancestors:
                status = f"reachable from {name} at {tip[:12]}"
            elif complete:
                status = f"not in fetched {name} history at {tip[:12]}"
            else:
                status = f"unknown (history scan limit for {name} at {tip[:12]})"
            row["git_ancestry"] = status
