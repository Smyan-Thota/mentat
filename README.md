# Mentat

**Zero-daemon local flight recorder and verified memory across coding agents.**

If you switch between Claude Code, Codex, Cursor, and Grok Build, your engineering history is split across incompatible local transcripts, Git branches, PR comments, and Markdown notes. Half of it disappears when clients prune old sessions or you delete worktrees.

Mentat indexes your local agent transcripts, Git history, PR reviews, and curated Markdown memory into a single private SQLite database with optional local ONNX neural embeddings (`bge-base-en-v1.5`). No background server, no cloud sync, zero idle RAM.

## What makes Mentat different

- **Cross-harness capture:** Native incremental parsers for Claude Code, Codex, Cursor, and Grok Build transcripts, plus Git repos, GitHub PR reviews (via `gh`), Markdown memory directories, and custom JSONL snapshots.
- **Provenance over vibes:** Every result cites its exact file path, transcript line, commit SHA, or PR comment. `mentat check` walks your local `origin/HEAD` ref (`GIT_NO_LAZY_FETCH=1`, offline) to tell you whether a recalled commit is actually reachable on the default branch.
- **Hybrid BM25 + local neural search:** Combines FTS5 Porter BM25, quantized ONNX `bge-base-en-v1.5` cosine search over an atomic `float16` memory-mapped sidecar, trigram fallback, source-tier weights, recency half-life decay, and MMR diversity filtering.
- **Zero daemon, zero core dependencies:** Core CLI and stdio MCP server run on Python 3.10+ stdlib only. Neural embeddings are an optional `[neural]` extra (~110 MB quantized model, `<10 ms` cosine scan over 60k+ chunks on Apple Silicon).
- **Scrubbed before indexing:** Redacts private keys, GitHub/OpenAI/Slack/AWS tokens, and password/authorization assignments before writing to SQLite.

## Architecture

```text
  [1. DISCOVER & PARSE]               [2. STORE & TRIGGER]             [3. EMBED (OPTIONAL)]
  Claude / Codex / Cursor / Grok      SQLite WAL (0600 perms)          ONNX bge-base-en-v1.5
  Git log / Markdown / PRs / JSONL ─► docs + FTS5 (porter unicode61) ─► doc_vectors (float16)
  (secret redaction + fingerprinting)  triggers keep FTS & vectors      atomic mmap sidecar
                                       strictly in sync                 (.vectors.f16 + .idx)
                                                    │
                                                    ▼
                                      [4. HYBRID RETRIEVAL & VERIFY]
                                      4-way RRF: Exact BM25 + ONNX cosine + OR/trigram + memory probe
                                      ─► source weight × recency half-life
                                      ─► MMR deduplication (Jaccard > 0.60, max 2 per URL)
                                      ─► live offline Git ancestry check (`mentat check`)
```

## Quickstart

```bash
# Core install (zero dependencies, FTS5 hybrid + Git verification + MCP server)
pip install -e .

# With local ONNX neural embeddings
pip install -e ".[neural]"
mentat model download
```

Initialize configuration and index your local agent history:

```bash
mentat init
mentat index --repo myapp=~/code/myapp
mentat status
```

Search or run an evidence check with Git commit ancestry verification:

```bash
mentat search "why did OAuth token refresh fail on mobile"
mentat check "JWT token refresh"
mentat retrospective --days 14
```

Backfill neural embeddings across your full archive:

```bash
mentat embed
```

## MCP Server (Claude Code, Cursor, Codex, Grok Build)

Mentat ships a zero-dependency stdio MCP server exposing `mentat_search`, `mentat_check`, `mentat_retrospective`, and `mentat_status`.

```json
{
  "mcpServers": {
    "mentat": {
      "command": "mentat",
      "args": ["mcp"]
    }
  }
}
```

## Configuration

`mentat init` creates `~/.config/mentat/config.toml`:

```toml
# Additional Markdown directories indexed as non-decaying curated memory:
memory_dirs = ["~/notes/architecture"]

# GitHub repositories ("owner/repo") for PR review sync via `mentat index --sync-github`:
github_repos = ["org/repo"]

# Local Git checkouts indexed and checked for commit ancestry:
[repos]
myapp = "~/code/myapp"
```

Environment overrides: `MENTAT_CONFIG`, `MENTAT_DATA_DIR`, `MENTAT_MODEL_DIR`.

## Development

```bash
pip install -e ".[neural,dev]"
pytest
```

## License

MIT
