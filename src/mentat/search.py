"""4-way RRF hybrid search: FTS5 BM25 + ONNX dense cosine + trigram + recency + MMR."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import re
import sqlite3

from .ingest.git_repo import annotate_git_ancestry
from .vectors import neural_available, vector_search

STOP_WORDS = frozenset(
    "a an are as at be by can did do does for from how i in is it me my of on our show "
    "that the this to us was we what when where which who why with would you your".split()
)

# (source weight, recency half-life in days; None = never decays)
SOURCE_PROFILE: dict[str, tuple[float, float | None]] = {
    "memory": (1.40, None),
    "codex-summary": (1.15, 180.0),
    "archive": (1.15, 180.0),
    "github-pr": (1.15, 180.0),
    "pr-review": (1.05, 90.0),
    "pr-discussion": (1.05, 90.0),
    "pr-inline": (1.05, 90.0),
    "pr-history": (1.05, 120.0),
    "notion": (1.05, 90.0),
    "grok-chat": (1.00, 60.0),
    "claude-chat": (1.00, 60.0),
    "codex-chat": (1.00, 60.0),
    "cursor-chat": (1.00, 60.0),
}


def query_terms(text: str) -> list[str]:
    words = list(dict.fromkeys(re.findall(r"[^\W_]+", text, flags=re.UNICODE)))
    if not words:
        raise ValueError("supply one or more search terms")
    return words


def source_multiplier(source: str, updated_at: str, now_ts: float) -> float:
    if source in SOURCE_PROFILE:
        weight, half_life = SOURCE_PROFILE[source]
    elif source.startswith(("git-", "worktree")):
        weight, half_life = 0.95, 90.0
    else:
        weight, half_life = 1.00, 60.0
    if half_life is None:
        return weight
    try:
        dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
        age_days = max(0.0, (now_ts - dt.timestamp()) / 86400.0)
    except ValueError:
        age_days = 90.0
    decay = 0.35 + 0.65 * (0.5 ** (age_days / half_life))
    return weight * decay


def _trigram_counts(text: str) -> dict[str, int]:
    clean = " " + re.sub(r"\s+", " ", text.lower())[:2500] + " "
    counts: dict[str, int] = {}
    for i in range(max(0, len(clean) - 2)):
        g = clean[i : i + 3]
        counts[g] = counts.get(g, 0) + 1
    return counts


def _trigram_cosine(query_counts: dict[str, int], query_norm: float, text: str) -> float:
    if not query_norm:
        return 0.0
    doc_counts = _trigram_counts(text)
    dot = sum(v * doc_counts[k] for k, v in query_counts.items() if k in doc_counts)
    if not dot:
        return 0.0
    doc_norm = math.sqrt(sum(v * v for v in doc_counts.values()))
    return dot / (query_norm * doc_norm) if doc_norm else 0.0


def _word_bigrams(text: str) -> set:
    toks = re.findall(r"[^\W_]+", text.lower())
    if len(toks) < 2:
        return set(toks)
    return {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def fts_lookup(
    db: sqlite3.Connection,
    words: list[str],
    sources: list[str],
    limit: int,
    *,
    newest: bool = False,
) -> list[dict]:
    expression = " AND ".join(f'"{word}"' for word in words)
    where = "AND d.source IN (" + ",".join("?" for _ in sources) + ")" if sources else ""
    order = "d.updated_at DESC, bm25(hits,3,1)" if newest else "bm25(hits,3,1), d.updated_at DESC"
    rows = db.execute(
        f"""
        SELECT d.source, d.source_id, d.title, d.url, d.updated_at,
               snippet(hits, 1, '[', ']', ' … ', 30) AS snippet
        FROM hits JOIN docs d ON d.id = hits.rowid
        WHERE hits MATCH ? {where}
        ORDER BY {order}, d.source, d.source_id
        LIMIT ?
        """,
        (expression, *sources, limit),
    )
    return [{**dict(row), "snippet": row["snippet"][:380], "title": row["title"][:180]} for row in rows]


def _fts_candidates(db: sqlite3.Connection, expression: str, sources: list[str], limit: int) -> list[dict]:
    where = "AND d.source IN (" + ",".join("?" for _ in sources) + ")" if sources else ""
    rows = db.execute(
        f"""
        SELECT d.source, d.source_id, d.title, d.url, d.updated_at, d.text,
               snippet(hits, 1, '[', ']', ' … ', 30) AS snippet
        FROM hits JOIN docs d ON d.id = hits.rowid
        WHERE hits MATCH ? {where}
        ORDER BY bm25(hits, 3, 1), d.updated_at DESC, d.source, d.source_id
        LIMIT ?
        """,
        (expression, *sources, limit),
    )
    return [dict(row) for row in rows]


def hybrid_search(
    db: sqlite3.Connection,
    db_path: Path,
    query: str,
    *,
    sources: list[str] | None = None,
    limit: int = 8,
    use_vectors: bool = True,
    model_dir: Path | None = None,
) -> tuple[list[dict], bool, bool]:
    """Run hybrid RRF retrieval; returns (results, exact_found, used_vectors)."""
    words = query_terms(query)
    source_filter = list(sources or [])
    meaningful = list(dict.fromkeys(w.lower() for w in words if w.lower() not in STOP_WORDS))[:20]
    terms = meaningful or [w.lower() for w in words[:20]]
    pool = max(limit * 5, 36)

    exact_expr = " AND ".join(f'"{w}"' for w in words)
    exact_hits = _fts_candidates(db, exact_expr, source_filter, pool)
    exact_found = bool(exact_hits)

    vector_hits: list[dict] = []
    memory_vec_hits: list[dict] = []
    if use_vectors and neural_available(db_path.parent, model_dir):
        vector_hits = vector_search(db, db_path, query, model_dir=model_dir, sources=source_filter, limit=pool)
        if not source_filter or "memory" in source_filter:
            memory_vec_hits = vector_search(
                db, db_path, query, model_dir=model_dir, sources=["memory"], limit=12, min_sim=0.38
            )

    or_expr = " OR ".join(f'"{w}"' for w in terms)
    or_raw = _fts_candidates(db, or_expr, source_filter, 120) if terms else []
    q_counts = _trigram_counts(" ".join(terms))
    q_norm = math.sqrt(sum(v * v for v in q_counts.values()))
    min_terms = 2 if len(terms) >= 2 else 1

    relaxed_ranked = []
    for item in or_raw:
        haystack = (item["title"] + " " + item["text"][:4000]).lower()
        matched = [w for w in terms if w in haystack]
        if len(matched) < min_terms and not exact_found:
            continue
        cov = len(matched) / max(1, len(terms))
        sim = _trigram_cosine(q_counts, q_norm, item["title"] + " " + item["snippet"] + " " + item["text"][:1200])
        relaxed_ranked.append((cov * 0.65 + sim * 0.35, item))
    relaxed_ranked.sort(key=lambda pair: pair[0], reverse=True)
    relaxed_hits = [item for _, item in relaxed_ranked[:pool]]

    memory_hits = []
    if (not source_filter or "memory" in source_filter) and terms:
        mem_raw = _fts_candidates(db, or_expr, ["memory"], 20)
        for item in mem_raw:
            haystack = (item["title"] + " " + item["text"][:4000]).lower()
            matched = [w for w in terms if w in haystack]
            if len(matched) >= min_terms:
                sim = _trigram_cosine(q_counts, q_norm, item["title"] + " " + item["text"][:1500])
                memory_hits.append((len(matched) / len(terms) * 0.70 + sim * 0.30, item))
        memory_hits.sort(key=lambda pair: pair[0], reverse=True)
        memory_hits = [item for _, item in memory_hits[:12]]

    fused: dict[tuple[str, str], float] = {}
    records: dict[tuple[str, str], dict] = {}

    def accumulate(items: list[dict], weight: float, *, bonus: bool = False, vec_bonus: bool = False) -> None:
        for rank, item in enumerate(items):
            key = (item["source"], item["source_id"])
            records.setdefault(key, item)
            add_score = weight / (60.0 + rank + 1.0)
            if bonus:
                if rank == 0:
                    add_score += 0.05
                elif rank <= 2:
                    add_score += 0.02
            elif vec_bonus:
                sim = float(item.get("vector_sim", 0.0))
                if rank == 0 and sim >= 0.62:
                    add_score += 0.03
                elif rank <= 2 and sim >= 0.58:
                    add_score += 0.015
            fused[key] = fused.get(key, 0.0) + add_score

    accumulate(exact_hits, 1.0, bonus=True)
    accumulate(vector_hits, 1.15, vec_bonus=True)
    accumulate(relaxed_hits, 0.50 if vector_hits else 0.65)
    accumulate(memory_hits, 0.85 if memory_vec_hits else 0.95)
    accumulate(memory_vec_hits, 0.90)

    now_ts = datetime.now(timezone.utc).timestamp()
    scored = [
        (rrf_score * source_multiplier(records[key]["source"], records[key]["updated_at"], now_ts), records[key])
        for key, rrf_score in fused.items()
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)

    selected: list[dict] = []
    selected_bigrams: list[set] = []
    url_counts: dict[str, int] = {}
    for _, item in scored:
        base_url = item["url"].partition("#")[0]
        if url_counts.get(base_url, 0) >= 2:
            continue
        bg = _word_bigrams(item["snippet"] or item["text"][:400])
        if any(_jaccard(bg, prev) > 0.60 for prev in selected_bigrams):
            continue
        selected_bigrams.append(bg)
        url_counts[base_url] = url_counts.get(base_url, 0) + 1
        selected.append({
            "source": item["source"],
            "source_id": item["source_id"],
            "title": item["title"][:180],
            "url": item["url"],
            "updated_at": item["updated_at"],
            "snippet": item["snippet"][:380],
        })
        if len(selected) == limit:
            break

    return selected, exact_found, bool(vector_hits or memory_vec_hits)


def check_evidence(
    db: sqlite3.Connection,
    db_path: Path,
    query: str,
    *,
    sources: list[str] | None = None,
    limit: int = 8,
    use_vectors: bool = True,
    model_dir: Path | None = None,
    extra_repos: dict[str, Path] | None = None,
) -> dict:
    """Rank top matches, add newest exact match per source, and verify Git commit ancestry."""
    words = query_terms(query)
    source_filter = list(sources or [])
    results, exact_found, used_vectors = hybrid_search(
        db,
        db_path,
        query,
        sources=source_filter,
        limit=limit,
        use_vectors=use_vectors,
        model_dir=model_dir,
    )
    partial = not exact_found

    keyed: dict[tuple[str, str], dict] = {}
    for rank, row in enumerate(results, 1):
        row["selected_by"] = [f"relevance #{rank}"]
        keyed[(row["source"], row["source_id"])] = row

    available = source_filter or [r[0] for r in db.execute("SELECT DISTINCT source FROM docs ORDER BY source")]
    if not partial:
        for source in dict.fromkeys(available):
            for row in fts_lookup(db, words, [source], 1, newest=True):
                key = (row["source"], row["source_id"])
                if key not in keyed:
                    keyed[key] = {**row, "selected_by": []}
                keyed[key]["selected_by"].append(f"newest in {source}")

    values = list(keyed.values())
    annotate_git_ancestry(db, values, extra_repos=extra_repos)

    if not partial:
        match_desc = "Hybrid exact + neural matches across title and body." if used_vectors else "All terms matched."
    elif used_vectors:
        match_desc = "Neural semantic + partial keyword matches."
    else:
        match_desc = "Partial keyword matches."

    report: dict = {
        "scope": "Historical evidence from local snapshots. Verify consequential claims against their owning source.",
        "match": match_desc,
        "terms": words,
        "used_vectors": used_vectors,
        "results": values,
    }
    if any("git_ancestry" in row for row in values):
        report["git_scope"] = (
            "Ancestry checks the exact SHA against this machine's fetched default branch. "
            "Squash merges can have a different SHA."
        )
    return report
