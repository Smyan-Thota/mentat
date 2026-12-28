"""Zero-dependency stdio MCP server exposing Mentat retrieval tools over JSON-RPC 2.0."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from . import __version__
from .config import MentatConfig
from .retrospective import build_retrospective
from .search import check_evidence, hybrid_search
from .store import connect
from .vectors import vector_status

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "mentat_search",
        "description": "Search local coding agent transcripts, Git commits, PR reviews, and curated Markdown memory using hybrid BM25 + local ONNX embeddings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language question or exact symbols/terms to search."},
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional source filter (e.g. memory, claude-chat, codex-chat, cursor-chat, grok-chat, pr-review).",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "mentat_check",
        "description": "Search local history, include the newest matching record per source, and verify Git commit ancestry against local fetched origin/HEAD.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Query terms or question to check against historical evidence."},
                "sources": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "mentat_retrospective",
        "description": "List recent GitHub PR review feedback cross-referenced with agent chat sessions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "minimum": 1, "maximum": 365, "default": 7},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 8},
            },
        },
    },
    {
        "name": "mentat_status",
        "description": "Report indexed document counts per source and local ONNX neural embedding coverage.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _handle_tool_call(name: str, arguments: dict[str, Any], cfg: MentatConfig, db_path: Path) -> Any:
    if not db_path.is_file():
        raise ValueError(f"Mentat database not found at {db_path}. Run `mentat index` first.")
    with connect(db_path, write=False) as db:
        if name == "mentat_search":
            query = str(arguments.get("query", "")).strip()
            sources = arguments.get("sources") or []
            limit = max(1, min(30, int(arguments.get("limit", 8))))
            results, exact_found, used_vectors = hybrid_search(
                db, db_path, query, sources=sources, limit=limit, model_dir=cfg.model_dir
            )
            return {"exact_found": exact_found, "used_vectors": used_vectors, "results": results}
        if name == "mentat_check":
            query = str(arguments.get("query", "")).strip()
            sources = arguments.get("sources") or []
            limit = max(1, min(30, int(arguments.get("limit", 8))))
            return check_evidence(
                db, db_path, query, sources=sources, limit=limit, model_dir=cfg.model_dir, extra_repos=cfg.repos
            )
        if name == "mentat_retrospective":
            days = max(1, min(365, int(arguments.get("days", 7))))
            limit = max(1, min(30, int(arguments.get("limit", 8))))
            return {"days": days, "items": build_retrospective(db, days=days, limit=limit)}
        if name == "mentat_status":
            counts = dict(db.execute("SELECT source, COUNT(*) FROM docs GROUP BY source ORDER BY source"))
            counts["_vectors"] = vector_status(db, db_path, cfg.model_dir)
            return counts
    raise ValueError(f"unknown tool: {name}")


def dispatch_request(msg: dict[str, Any], cfg: MentatConfig, db_path: Path) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request object; returns response dict or None for notifications."""
    method = msg.get("method")
    req_id = msg.get("id")
    if req_id is None:
        return None  # Notification (e.g. notifications/initialized)

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    try:
        if method == "initialize":
            return ok({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mentat", "version": __version__},
            })
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": TOOLS})
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            payload = _handle_tool_call(tool_name, tool_args, cfg, db_path)
            return ok({
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                "isError": False,
            })
        return err(-32601, f"Method not found: {method}")
    except Exception as exc:
        if method == "tools/call":
            return ok({"content": [{"type": "text", "text": str(exc)}], "isError": True})
        return err(-32000, str(exc))


def serve_stdio(cfg: MentatConfig, db_path: Path) -> None:
    """Run the MCP JSON-RPC loop over newline-delimited stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
            continue
        response = dispatch_request(msg, cfg, db_path)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
