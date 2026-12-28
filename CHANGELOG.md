# Changelog

## v0.2.0 — Pure-Blood Native Rewrite

Complete rewrite of Mentat from Python/ONNX to a single zero-dependency native binary written in **Blood**.

### Added
- **Pure-Blood 12-layer BERT-base (`bert.blood`):** Memory-mapped GGUF loader (`pkg/gguf`), WordPiece tokenizer, exact Abramowitz & Stegun `erf` GELU, `[CLS]` pooling with L2 normalization, and BLAS `sgemm` (`blas.cblas.Live`, Apple Accelerate on macOS).
- **Verified model download (`mentat model download` / `mentat model status`):** Downloads `bge-base-en-v1.5-f16.gguf` and verifies exact SHA-256 via `std.crypto.Sha256` before atomic install.
- **Native storage & vector sidecar (`store.blood`, `vectors.blood`):** Embedded `bsqlite` SQLite 3 WAL with FTS5 `porter unicode61` triggers, symlink refusal, H2 Markdown + sliding chunking, IEEE-754 `f32 -> f16` encoding, and zero-copy mmap `.vectors.f16`/`.idx`/`.json` sidecar searched with `blas.Blas.sgemv`.
- **Native cross-agent ingestion & offline Git ancestry (`ingest.blood`):** Incremental parsers for Claude Code, Codex (including pure-Blood `std.compress.zstd` decompression for `.jsonl.zst` archives), Cursor, Grok Build, Markdown memory, custom JSONL snapshots, optional GitHub PR review sync (`--sync-github` via `gh api`), and zero-subprocess `pkg/git` commit indexing and `origin/HEAD` DAG ancestry checks.
- **TOML configuration (`config.blood`):** First-party `pkg/toml` parsing for `~/.config/mentat/config.toml`, `mentat init`, `~` expansion, and environment variable overrides.
- **PR Retrospective & 4-tool stdio MCP server (`search.blood`, `mcp_srv.blood`):** Native `pkg/mcp` + `pkg/mcp/stdio` server preloading the warm GGUF model and serving `mentat_search`, `mentat_check`, `mentat_retrospective`, and `mentat_status`.
- **CLI benchmark (`mentat bench`):** Measures GGUF model load, BERT query embed, mmap vector scan, and full 4-way RRF latency on any local archive.

### Improved
- **Relaxed-OR FTS5 retrieval:** Prioritizes discriminative terms and queries all deduplicated meaningful terms (up to 20) instead of capping at 8 or early-stopping, tracking Porter-stemmed FTS5 term-match counts directly from `bsqlite` so inflected variants count toward coverage.
- **Density-window snippet highlighting:** Selects the highest distinct-term-density window around matched keywords (including stem variants) and highlights matched tokens in `[word]` brackets.
- **Cold-start latency:** Cold CLI hybrid search drops from ~0.52 s (Python + ONNX Runtime) to ~0.20 s on Apple Silicon (~2.6× faster) with zero runtime dependencies.

## v0.1.0 — Initial Python Release

Initial Python + optional ONNX Runtime release (`a8204f0`).
