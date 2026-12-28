"""Command-line interface for Mentat."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from . import __version__
from .config import DEFAULT_MODEL_NAME, SAMPLE_CONFIG, default_config_path, load_config
from .ingest import refresh_index
from .ingest.github_pr import sync_github_prs
from .mcp_server import serve_stdio
from .retrospective import build_retrospective
from .search import check_evidence, hybrid_search
from .store import connect
from .vectors import download_model, embed_missing, neural_available, vector_status


def _print_records(results: list[dict]) -> None:
    for r in results:
        reasons = " / ".join(r.get("selected_by", []))
        header = f"{r['updated_at'][:10]}  {r['source']}  {r['title']}"
        print(header + (f"  ({reasons})" if reasons else ""))
        if "git_ancestry" in r:
            print("  Exact commit: " + r["git_ancestry"])
        if r.get("snippet"):
            print("  " + r["snippet"])
        print(f"  {r['url']}  ({r['source_id']})")
    if not results:
        print("No matches.")


def _parse_repo_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out = []
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not sep or not name or not value:
            raise ValueError(f"expected --repo NAME=PATH, got {spec!r}")
        out.append((name, Path(value)))
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mentat",
        description="Zero-daemon local flight recorder and verified hybrid memory across coding agents.",
    )
    parser.add_argument("--version", action="version", version=f"mentat {__version__}")
    parser.add_argument("--config", type=Path, help="path to config.toml")
    parser.add_argument("--database", type=Path, help="override SQLite database path")

    subs = parser.add_subparsers(dest="action", required=True)

    init_cmd = subs.add_parser("init", help="write a starter config file at ~/.config/mentat/config.toml")
    init_cmd.add_argument("--force", action="store_true", help="overwrite an existing config file")

    index_cmd = subs.add_parser("index", help="incrementally index local transcripts, memory, repos, and snapshots")
    index_cmd.add_argument("--import-jsonl", action="extend", nargs="+", default=[], help="JSONL snapshot files")
    index_cmd.add_argument("--repo", action="append", default=[], metavar="NAME=PATH", help="register a local Git repo")
    index_cmd.add_argument("--sync-github", action="store_true", help="sync configured GitHub PR reviews via `gh` first")
    index_cmd.add_argument("--embed-limit", type=int, default=64, help="embed up to N un-indexed docs (0 to skip)")

    embed_cmd = subs.add_parser("embed", help="backfill local ONNX neural embeddings")
    embed_cmd.add_argument("--limit", type=int, default=0, help="max docs to embed (0 = all remaining)")
    embed_cmd.add_argument("--source", action="append", help="restrict source (repeatable)")
    embed_cmd.add_argument("--batch-size", type=int, default=32)

    model_cmd = subs.add_parser("model", help="manage local ONNX embedding weights")
    model_sub = model_cmd.add_subparsers(dest="model_action", required=True)
    dl_cmd = model_sub.add_parser("download", help="download quantized bge-base-en-v1.5 ONNX weights (~110 MB)")
    dl_cmd.add_argument("--dest", type=Path, help="destination directory")

    for name, desc in (
        ("search", "return top hybrid matches"),
        ("check", "compare top matches with newest per source and verify Git commit ancestry"),
    ):
        cmd = subs.add_parser(name, help=desc)
        cmd.add_argument("query")
        cmd.add_argument("--source", action="append", help="restrict source (repeatable)")
        cmd.add_argument("--limit", type=int, choices=range(1, 51), metavar="1..50", default=8)
        cmd.add_argument("--json", action="store_true")
        cmd.add_argument("--no-vectors", action="store_true", help="disable ONNX dense vector search")

    retro_cmd = subs.add_parser("retrospective", help="inspect recent GitHub PR feedback cross-referenced with chats")
    retro_cmd.add_argument("--days", type=int, choices=range(1, 366), metavar="1..365", default=7)
    retro_cmd.add_argument("--limit", type=int, choices=range(1, 51), metavar="1..50", default=8)
    retro_cmd.add_argument("--json", action="store_true")

    subs.add_parser("status", help="report indexed records per source and vector coverage")
    subs.add_parser("doctor", help="check discovered agent homes, neural runtime, and database health")
    subs.add_parser("mcp", help="run stdio MCP server (JSON-RPC 2.0) for coding agents")
    return parser


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    db_path = (args.database or cfg.db_path).expanduser().absolute()

    try:
        if args.action == "init":
            target = (args.config or default_config_path()).expanduser()
            if target.exists() and not args.force:
                print(f"Config already exists at {target} (pass --force to overwrite).")
                return 0
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(SAMPLE_CONFIG, encoding="utf-8")
            print(f"Wrote starter config to {target}")
            return 0

        if args.action == "model" and args.model_action == "download":
            dest = args.dest or cfg.model_dir or (cfg.data_dir / "models" / DEFAULT_MODEL_NAME)
            path = download_model(dest)
            print(f"Model ready at {path}")
            return 0

        if args.action == "mcp":
            serve_stdio(cfg, db_path)
            return 0

        if args.action == "doctor":
            info = {
                "config_path": str((args.config or default_config_path()).expanduser()),
                "database": str(db_path),
                "database_exists": db_path.is_file(),
                "sources_found": {
                    "claude": cfg.claude_dir.is_dir(),
                    "codex": cfg.codex_dir.is_dir(),
                    "cursor": cfg.cursor_dir.is_dir(),
                    "grok": cfg.grok_dir.is_dir(),
                },
                "neural_ready": neural_available(db_path.parent, cfg.model_dir),
            }
            if db_path.is_file():
                with connect(db_path, write=False) as db:
                    info["vectors"] = vector_status(db, db_path, cfg.model_dir)
            print(json.dumps(info, indent=2))
            return 0

        write_mode = args.action in ("index", "embed")
        if not write_mode and not db_path.is_file():
            sys.exit(f"Database not found at {db_path}. Run `mentat index` first.")

        with connect(db_path, write=write_mode) as db:
            if args.action == "index":
                if args.sync_github and cfg.github_repos:
                    sync_github_prs(cfg.github_repos, cfg.imports_dir, cfg.reviews_dir)
                summary = refresh_index(
                    db,
                    cfg,
                    extra_jsonl=[Path(p) for p in args.import_jsonl],
                    extra_repos=_parse_repo_specs(args.repo),
                )
                if args.embed_limit != 0 and neural_available(db_path.parent, cfg.model_dir):
                    summary["vectors"] = embed_missing(
                        db, db_path, model_dir=cfg.model_dir, limit=args.embed_limit
                    )
                print(json.dumps(summary, indent=2))
                return 0

            if args.action == "embed":
                if not neural_available(db_path.parent, cfg.model_dir):
                    sys.exit(
                        "ONNX neural runtime or model unavailable. Install `mentat-recall[neural]` "
                        "and run `mentat model download`."
                    )
                stats = embed_missing(
                    db,
                    db_path,
                    model_dir=cfg.model_dir,
                    limit=args.limit,
                    sources=args.source,
                    batch_size=args.batch_size,
                    progress=True,
                )
                print(json.dumps(stats, indent=2))
                return 0

            if args.action == "search":
                results, exact_found, used_vectors = hybrid_search(
                    db,
                    db_path,
                    args.query,
                    sources=args.source or [],
                    limit=args.limit,
                    use_vectors=not args.no_vectors,
                    model_dir=cfg.model_dir,
                )
                if args.json:
                    print(json.dumps(results, ensure_ascii=False, indent=2))
                else:
                    if not exact_found and results:
                        label = (
                            "Neural + hybrid matches; verify the cited source."
                            if used_vectors
                            else "Partial keyword matches; verify the cited source."
                        )
                        print(label)
                    _print_records(results)
                return 0

            if args.action == "check":
                report = check_evidence(
                    db,
                    db_path,
                    args.query,
                    sources=args.source or [],
                    limit=args.limit,
                    use_vectors=not args.no_vectors,
                    model_dir=cfg.model_dir,
                    extra_repos=cfg.repos,
                )
                if args.json:
                    print(json.dumps(report, ensure_ascii=False, indent=2))
                else:
                    print(report["scope"])
                    if "git_scope" in report:
                        print(report["git_scope"])
                    print(f"{report['match']} Terms: {', '.join(report['terms'])}")
                    _print_records(report["results"])
                return 0

            if args.action == "retrospective":
                items = build_retrospective(db, days=args.days, limit=args.limit)
                if args.json:
                    print(json.dumps(items, ensure_ascii=False, indent=2))
                else:
                    print(f"Last {args.days} days: {len(items)} PR review threads")
                    for item in items:
                        print(f"\n{item['date']}  {item['title']}\n  {item['url']}\n  {item['excerpt']}")
                        for chat_url in item["related_chats"]:
                            print(f"  Related chat: {chat_url}")
                return 0

            if args.action == "status":
                counts = dict(db.execute("SELECT source, COUNT(*) FROM docs GROUP BY source ORDER BY source"))
                counts["_vectors"] = vector_status(db, db_path, cfg.model_dir)
                print(json.dumps(counts, indent=2))
                return 0
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
