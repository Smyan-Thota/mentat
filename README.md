# Mentat

**Zero-daemon local flight recorder and verified memory across coding agents, compiled to a single native binary in [Blood](https://github.com/blood-lang/blood).**

If you switch between Claude Code, Codex, Cursor, and Grok Build, your engineering history is split across incompatible local transcripts, Git branches, PR reviews, and Markdown notes. Half of it disappears when clients prune old sessions or you delete worktrees.

Mentat indexes your local agent transcripts, Git commit history, PR reviews, and curated Markdown memory into a single private SQLite database with built-in local neural embeddings (`bge-base-en-v1.5` GGUF). Zero Python, zero ONNX Runtime, zero `git` or `zstd` subprocesses, no background daemon, no cloud sync, and zero idle RAM.

## Highlights

- **Single native binary (~6.8 MB):** Built in pure Blood using `bsqlite` (SQLite 3 WAL + FTS5 `porter unicode61`), `gguf` + `blas.cblas` (Apple Accelerate / OpenBLAS), `git` (native object store + rev-walk), `std.compress.zstd`, `toml`, and `mcp`/`mcp.stdio`.
- **Cross-harness incremental capture:** Native parsers for Claude Code (`.jsonl`), Codex (`.jsonl` and zstd-compressed `.jsonl.zst` archives plus rollout summaries), Cursor (`.jsonl`), Grok Build (`.jsonl`), curated Markdown memory, custom JSONL snapshots, local Git checkouts, and optional GitHub PR review sync (`gh api`).
- **Provenance and offline Git verification:** Every result cites its file path, transcript line, commit SHA, or PR comment. `mentat check` walks your local `origin/HEAD` ref directly in-process via `pkg/git` to report whether a recalled commit SHA is actually reachable on the default branch.
- **4-way RRF hybrid search:** Fuses exact `AND` FTS5 BM25, local 12-layer BERT-base (`bge-base-en-v1.5` f16 GGUF) cosine search over an atomic memory-mapped `.vectors.f16` sidecar, prioritized all-term relaxed-`OR` FTS5 with Porter-stem coverage tracking + trigram reranking, and a dedicated curated-memory probe, followed by source-tier weights, recency half-life decay, and MMR Jaccard deduplication.
- **High-density `[term]` snippet highlighting:** Selects the highest distinct-term-density window around matched keywords (including stem variants) and highlights matches in brackets.
- **Scrubbed before indexing:** Redacts private keys, GitHub/OpenAI/Slack/AWS tokens, and credential assignments before writing to SQLite.

## Architecture

```text
  [1. DISCOVER & PARSE]               [2. STORE & TRIGGER]             [3. EMBED (LOCAL GGUF)]
  Claude / Codex (.zst) / Cursor      bsqlite WAL + FTS5               Pure-Blood 12-layer BERT
  Grok / Git (pkg/git) / Markdown  ─► (porter unicode61)            ─► bge-base-en-v1.5 (f16 GGUF)
  PR reviews (gh) / JSONL snapshots   triggers keep FTS & vectors      Accelerate/BLAS sgemm/sgemv
  (secret redaction + stamping)       strictly in sync                 atomic mmap .vectors.f16
                                                    │
                                                    ▼
                                      [4. HYBRID RETRIEVAL & VERIFY]
                                      4-way RRF: Exact BM25 + BERT cosine + relaxed-OR + memory probe
                                      ─► source weight × recency half-life
                                      ─► MMR deduplication (Jaccard > 0.60, max 2 per URL)
                                      ─► live offline pkg/git ancestry check (`mentat check`)
```

## Benchmarks

Measured on Apple Silicon (arm64) against a live 62,947-document archive with a 9,276-chunk (13.59 MB) `.vectors.f16` sidecar:

| Operation | Latency |
| --- | --- |
| GGUF model load (209 MB mmap + f16 unpack) | ~66 ms |
| 12-layer BERT-base query embedding (`sgemm`) | ~17 ms |
| Dense vector search (embed + mmap + `sgemv`) | ~36 ms |
| Full 4-way hybrid RRF search (warm) | ~246 ms |
| Cold CLI search wall-clock | ~0.20–0.37 s (vs ~0.52 s Python/ONNX) |

## Installation

### From source (requires [Blood](https://github.com/blood-lang/blood) `v0.0.26+`)

```bash
git clone https://github.com/Smyan-Thota/mentat.git
cd mentat
blood build -o mentat
```

Install the compiled binary anywhere on your `PATH` (for example `/usr/local/bin/mentat` or `~/.local/bin/mentat`).

## Quickstart

Initialize configuration and download the local `bge-base-en-v1.5` GGUF model (verified by SHA-256):

```bash
mentat init
mentat model download
```

Index your local agent history and Git checkouts, then backfill neural embeddings:

```bash
mentat index --repo myapp=~/code/myapp
mentat embed
mentat status
```

Search, verify evidence against offline Git ancestry, or run a PR retrospective:

```bash
mentat search "why did OAuth token refresh fail on mobile"
mentat check "JWT token refresh"
mentat retrospective --days 14
```

To sync GitHub pull requests and review comments configured in `github_repos` (requires an authenticated `gh` CLI):

```bash
mentat index --sync-github
```

## MCP Server (Claude Code, Cursor, Codex, Grok Build)

Mentat includes a native stdio JSON-RPC 2.0 MCP server that preloads the BERT GGUF model once per session and exposes four tools: `mentat_search`, `mentat_check`, `mentat_retrospective`, and `mentat_status`.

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
index_default_sources = true

# Additional Markdown directories indexed as non-decaying curated memory:
memory_dirs = ["~/notes/architecture"]

# GitHub repositories ("owner/repo") for PR review sync via `mentat index --sync-github`:
github_repos = ["org/repo"]

# Local Git checkouts indexed and checked offline for commit ancestry:
[repos]
myapp = "~/code/myapp"

# Custom JSONL snapshots (source_name = path):
[jsonl_sources]
archive = "~/exports/notes.jsonl"
```

Environment overrides:
- `MENTAT_CONFIG`: Path to `config.toml`
- `MENTAT_DATA_DIR`: Default data directory (defaults to `~/Library/Application Support/Mentat` on macOS, `$XDG_DATA_HOME/mentat` or `~/.local/share/mentat` elsewhere)
- `MENTAT_DB`: Direct path override for the SQLite database file
- `MENTAT_GGUF_MODEL`: Direct path override for `bge-base-en-v1.5-f16.gguf`

## Development

```bash
blood check
blood test --engine native
blood lint
blood build -o mentat
```

## License

MIT
