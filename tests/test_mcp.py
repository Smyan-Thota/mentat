import json
from pathlib import Path

from mentat.config import MentatConfig
from mentat.mcp_server import dispatch_request
from mentat.store import connect, upsert_doc


def test_mcp_initialize_list_and_search_call(tmp_path: Path):
    cfg = MentatConfig(data_dir=tmp_path)
    with connect(cfg.db_path, write=True) as db:
        upsert_doc(
            db,
            "memory:arch.md",
            "memory",
            "arch.md",
            "Auth Architecture",
            "All services validate Cognito JWT signatures locally using cached JWKS keys.",
            "file:///arch.md",
            "2026-12-25T00:00:00Z",
        )
        db.commit()

    init_resp = dispatch_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, cfg, cfg.db_path)
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "mentat"

    # Notifications return None
    assert dispatch_request({"jsonrpc": "2.0", "method": "notifications/initialized"}, cfg, cfg.db_path) is None

    list_resp = dispatch_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, cfg, cfg.db_path)
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"mentat_search", "mentat_check", "mentat_retrospective", "mentat_status"} == tool_names

    call_resp = dispatch_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "mentat_search", "arguments": {"query": "Cognito JWKS", "limit": 3}},
        },
        cfg,
        cfg.db_path,
    )
    assert call_resp["result"]["isError"] is False
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["results"][0]["source_id"] == "arch.md"
