import json
import subprocess
from pathlib import Path

from mentat.config import MentatConfig
from mentat.ingest import refresh_index
from mentat.store import connect


def _make_git_repo(path: Path) -> str:
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "dev@example.com"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Dev"], check=True)
    (path / "app.py").write_text("print('hello')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "app.py"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "--no-gpg-sign", "-m", "feat: add initial app entrypoint"], check=True, stdout=subprocess.DEVNULL)
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"]).decode().strip()


def test_ingests_all_native_sources_and_git_repo(tmp_path: Path):
    uid = "11111111-2222-3333-4444-555555555555"

    # Claude transcript
    claude_dir = tmp_path / "claude"
    (claude_dir / "proj").mkdir(parents=True)
    (claude_dir / "proj" / f"{uid}.jsonl").write_text(
        json.dumps({
            "type": "user",
            "uuid": "u1",
            "timestamp": "2026-12-20T10:00:00Z",
            "message": {"role": "user", "content": "Investigate webhook retry storms"},
        }) + "\n" + json.dumps({
            "type": "assistant",
            "uuid": "a1",
            "timestamp": "2026-12-20T10:01:00Z",
            "message": {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "Added exponential backoff with jitter."}]},
        }) + "\n",
        encoding="utf-8",
    )

    # Codex transcript
    codex_dir = tmp_path / "codex"
    (codex_dir / "sessions").mkdir(parents=True)
    (codex_dir / "sessions" / f"rollout-{uid}.jsonl").write_text(
        json.dumps({
            "type": "response_item",
            "timestamp": "2026-12-21T12:00:00Z",
            "payload": {"type": "message", "id": "m1", "role": "user", "content": [{"type": "input_text", "text": "Fix Postgres deadlock in billing worker"}]},
        }) + "\n",
        encoding="utf-8",
    )

    # Cursor transcript
    cursor_dir = tmp_path / "cursor"
    c_file = cursor_dir / "workspace" / "agent-transcripts" / uid / f"{uid}.jsonl"
    c_file.parent.mkdir(parents=True)
    c_file.write_text(
        json.dumps({
            "role": "user",
            "message": {"content": [{"type": "text", "text": "<timestamp>Monday, Dec 21, 2026, 2:00 PM (UTC-8)</timestamp><user_query>Speed up Vite cold start</user_query>"}]},
        }) + "\n" + json.dumps({
            "role": "assistant",
            "message": {"content": [{"type": "text", "text": "Pre-bundled icon imports."}]},
        }) + "\n" + json.dumps({"type": "turn_ended", "status": "success"}) + "\n",
        encoding="utf-8",
    )

    # Grok transcript + memory
    grok_dir = tmp_path / "grok"
    g_file = grok_dir / "agent-host/projects/demo/agent-transcripts" / uid / f"{uid}.jsonl"
    g_file.parent.mkdir(parents=True)
    g_file.write_text(
        json.dumps({
            "role": "user",
            "message": {"content": [{"type": "text", "text": "<timestamp>Monday, Dec 22, 2026, 9:30 AM (UTC-8)</timestamp><user_query>Benchmark ONNX float16 memmap scan</user_query>"}]},
        }) + "\n",
        encoding="utf-8",
    )
    mem_dir = grok_dir / "memory-v2/global/topics"
    mem_dir.mkdir(parents=True)
    (mem_dir / "deploy.md").write_text("---\ntags: [ops]\n---\n# Deployment Rules\n\nAlways run migrations before flipping traffic.\n", encoding="utf-8")

    # JSONL snapshot
    imports_dir = tmp_path / "data/imports"
    imports_dir.mkdir(parents=True)
    (imports_dir / "prs.jsonl").write_text(
        json.dumps({
            "source": "pr-review",
            "source_id": "org/app#42/r/1",
            "title": "org/app#42 review by alice",
            "text": "Please verify idempotency key uniqueness.",
            "url": "https://github.com/org/app/pull/42#pullrequestreview-1",
            "updated_at": "2026-12-23T15:00:00Z",
        }) + "\n",
        encoding="utf-8",
    )

    # Git repo
    repo = tmp_path / "repos/demo"
    sha = _make_git_repo(repo)

    cfg = MentatConfig(
        data_dir=tmp_path / "data",
        repos={"demo": repo},
        claude_dir=claude_dir,
        codex_dir=codex_dir,
        cursor_dir=cursor_dir,
        grok_dir=grok_dir,
    )

    with connect(cfg.db_path, write=True) as db:
        first = refresh_index(db, cfg)
        assert first["updated_files"] == 6
        assert first["updated_repos"] == 1

        counts = dict(db.execute("SELECT source, COUNT(*) FROM docs GROUP BY source"))
        assert counts == {
            "claude-chat": 2,
            "codex-chat": 1,
            "cursor-chat": 1,
            "git-demo": 1,
            "grok-chat": 1,
            "memory": 1,
            "pr-review": 1,
        }
        commit_row = db.execute("SELECT source_id, title FROM docs WHERE source='git-demo'").fetchone()
        assert commit_row["source_id"] == sha
        assert "initial app entrypoint" in commit_row["title"]

        # Second refresh with no file changes should be a complete no-op.
        second = refresh_index(db, cfg)
        assert second["updated_files"] == 0
        assert second["updated_repos"] == 0
