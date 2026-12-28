import subprocess
from pathlib import Path

from mentat.ingest.git_repo import ingest_git_repo, register_repo
from mentat.search import check_evidence, hybrid_search
from mentat.store import connect, upsert_doc


def test_hybrid_search_recency_mmr_and_memory_boost(tmp_path: Path):
    db_path = tmp_path / "mentat.sqlite3"
    with connect(db_path, write=True) as db:
        # Curated memory doc (old timestamp, should not decay and should outrank stale chat)
        upsert_doc(
            db,
            "memory:deploy.md",
            "memory",
            "deploy.md",
            "Canary Deployment Rules",
            "Always run database migrations before shifting production canary traffic.",
            "file:///notes/deploy.md",
            "2025-01-01T00:00:00Z",
        )
        # Near-duplicate chat turns from same thread URL (distinct wording from memory, identical to each other)
        for i in range(4):
            upsert_doc(
                db,
                "claude:t1",
                "claude-chat",
                f"t1/m{i}",
                "Canary deployment check",
                "Investigated database migrations during canary traffic rollout on kubernetes cluster beta.",
                f"file:///chats/t1.jsonl#L{i}",
                "2025-06-01T12:00:00Z",
            )
        db.commit()

        results, exact_found, used_vectors = hybrid_search(
            db, db_path, "database migrations canary traffic", limit=5, use_vectors=False
        )
        assert exact_found is True
        assert used_vectors is False
        assert results[0]["source"] == "memory"
        # MMR should collapse the 4 identical chat turns down to 1
        chat_hits = [r for r in results if r["source"] == "claude-chat"]
        assert len(chat_hits) == 1


def test_check_annotates_git_ancestry(tmp_path: Path):
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(origin)], check=True, stdout=subprocess.DEVNULL)

    repo = tmp_path / "work"
    subprocess.run(["git", "clone", str(origin), str(repo)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "dev@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Dev"], check=True)
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "--no-gpg-sign", "-m", "fix: stabilize billing webhook"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "-C", str(repo), "push", "-u", "origin", "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "-C", str(repo), "remote", "set-head", "origin", "main"], check=True, stdout=subprocess.DEVNULL)

    # Unpushed side-branch commit
    subprocess.run(["git", "-C", str(repo), "checkout", "-b", "exp"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (repo / "exp.txt").write_text("exp\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "exp.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "--no-gpg-sign", "-m", "wip: experimental billing webhook tweak"], check=True, stdout=subprocess.DEVNULL)

    db_path = tmp_path / "mentat.sqlite3"
    with connect(db_path, write=True) as db:
        source, resolved = register_repo(db, "work", repo)
        ingest_git_repo(db, source, resolved)
        db.commit()

        report = check_evidence(db, db_path, "billing webhook", limit=5, use_vectors=False)
        by_title = {r["title"]: r.get("git_ancestry", "") for r in report["results"]}
        assert any("reachable from origin/main" in v for k, v in by_title.items() if "stabilize" in k)
        assert any("not in fetched origin/main" in v for k, v in by_title.items() if "experimental" in k)
