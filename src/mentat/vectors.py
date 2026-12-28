"""Local ONNX dense embeddings (BGE-base-en-v1.5) with atomic float16 mmap search."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from urllib.request import urlopen

try:
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    _DEPS_OK = True
except ImportError:
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]
    Tokenizer = None  # type: ignore[assignment]
    _DEPS_OK = False

MODEL_NAME = "bge-base-en-v1.5"
HF_BASE_URL = "https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main"
MODEL_FILES = ("config.json", "tokenizer.json", "onnx/model_quantized.onnx")
DIM = 768
MAX_TOKENS = 256
SEP_TOKEN_ID = 102
CHUNK_CHARS = 850
CHUNK_OVERLAP = 120
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

LONG_DOC_SOURCES = frozenset({"codex-summary", "notion", "github-pr", "pr-history"})
FULL_COVERAGE_SOURCES = frozenset({"memory", "archive"})

PRIORITY_CASE_SQL = """
CASE
  WHEN d.source IN ('memory', 'archive', 'codex-summary', 'github-pr', 'pr-history') THEN 0
  WHEN d.source IN ('notion', 'pr-discussion', 'pr-review', 'pr-inline') THEN 1
  WHEN d.source IN ('grok-chat', 'claude-chat', 'claude-desktop', 'cursor-chat',
                    'cursor-cli', 'cursor-desktop', 'codex-chat', 'codex-remote',
                    'chatgpt', 'claude-intermediate') THEN 2
  ELSE 3
END
"""

_ENCODERS: dict[Path, "_BgeEncoder"] = {}


def resolve_model_dir(data_dir: Path, configured: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    env_dir = os.environ.get("MENTAT_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    if configured is not None:
        candidates.append(configured.expanduser())
    candidates.extend([
        data_dir / "models" / MODEL_NAME,
        Path.home() / ".cache/mentat/models" / MODEL_NAME,
        Path.home() / ".supermemory/models/Xenova" / MODEL_NAME,
    ])
    for candidate in candidates:
        if (candidate / "onnx/model_quantized.onnx").is_file() and (candidate / "tokenizer.json").is_file():
            return candidate
    return None


def neural_available(data_dir: Path, configured: Path | None = None) -> bool:
    return _DEPS_OK and resolve_model_dir(data_dir, configured) is not None


def download_model(target_dir: Path) -> Path:
    """Download the quantized BGE-base-en-v1.5 ONNX weights from Hugging Face."""
    target_dir = target_dir.expanduser().absolute()
    for rel in MODEL_FILES:
        dest = target_dir / rel
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{HF_BASE_URL}/{rel}"
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        print(f"Downloading {url} -> {dest}", file=sys.stderr, flush=True)
        try:
            with urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dest)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise
    return target_dir


def split_spans(source: str, text: str) -> list[tuple[int, int]]:
    """Return character spans for chunks, preferring H2 Markdown headings for curated memory."""
    if source in FULL_COVERAGE_SOURCES:
        max_chunks = 20
    elif source in LONG_DOC_SOURCES:
        max_chunks = 6
    else:
        max_chunks = 2

    body = text.strip()
    if not body:
        return []
    step = max(200, CHUNK_CHARS - CHUNK_OVERLAP)
    spans: list[tuple[int, int]] = []

    if source in FULL_COVERAGE_SOURCES and "\n## " in body:
        sec_starts = [0]
        pos = body.find("\n## ")
        while pos != -1:
            sec_starts.append(pos + 1)
            pos = body.find("\n## ", pos + 4)
        sec_starts.append(len(body))
        for i in range(len(sec_starts) - 1):
            s_start, s_end = sec_starts[i], sec_starts[i + 1]
            if s_end - s_start <= CHUNK_CHARS:
                if body[s_start:s_end].strip():
                    spans.append((s_start, s_end))
            else:
                for sub in range(s_start, s_end, step):
                    sub_end = min(s_end, sub + CHUNK_CHARS)
                    if body[sub:sub_end].strip():
                        spans.append((sub, sub_end))
                    if len(spans) >= max_chunks or sub_end >= s_end:
                        break
            if len(spans) >= max_chunks:
                break
        if spans:
            return spans[:max_chunks]

    for start in range(0, len(body), step):
        end = min(len(body), start + CHUNK_CHARS)
        if body[start:end].strip():
            spans.append((start, end))
        if len(spans) >= max_chunks or end >= len(body):
            break
    return spans


def chunk_document(source: str, title: str, text: str) -> list[str]:
    header = f"{title[:180]}\n"
    body = text.strip()
    spans = split_spans(source, body)
    if not spans:
        return [header.strip()]
    return [header + body[s:e].strip() for s, e in spans]


def chunk_snippet(source: str, title: str, text: str, chunk_idx: int, max_chars: int = 380) -> str:
    body = text.strip()
    if not body:
        return title[:max_chars]
    spans = split_spans(source, body)
    if 0 <= chunk_idx < len(spans):
        start, end = spans[chunk_idx]
    else:
        start, end = 0, min(len(body), max_chars + 40)
    piece = " ".join(body[start : min(end, start + max_chars + 40)].split())
    if start > 0:
        piece = "… " + piece
    if start + max_chars + 40 < len(body):
        piece = piece[: max_chars - 2].rstrip() + " …"
    return piece[:max_chars]


def pad_and_terminate_batch(id_lists: list[list[int]], max_tokens: int = MAX_TOKENS, sep_id: int = SEP_TOKEN_ID):
    """Build padded input_ids and attention_mask, preserving trailing [SEP] on truncation."""
    max_len = min(max_tokens, max((len(ids) for ids in id_lists), default=1))
    max_len = max(1, max_len)
    n = len(id_lists)
    input_ids = np.zeros((n, max_len), dtype=np.int64)
    attention_mask = np.zeros((n, max_len), dtype=np.int64)
    for row, ids in enumerate(id_lists):
        if len(ids) > max_len:
            input_ids[row, : max_len - 1] = ids[: max_len - 1]
            input_ids[row, max_len - 1] = sep_id
            attention_mask[row, :max_len] = 1
        elif ids:
            length = len(ids)
            input_ids[row, :length] = ids
            attention_mask[row, :length] = 1
    return input_ids, attention_mask


def _content_digest(source: str, title: str, text: str) -> str:
    h = hashlib.sha256()
    h.update(source.encode("utf-8", "replace"))
    h.update(b"\0")
    h.update(title[:180].encode("utf-8", "replace"))
    h.update(b"\0")
    h.update(text[:8000].encode("utf-8", "replace"))
    return h.hexdigest()[:16]


class _BgeEncoder:
    def __init__(self, directory: Path):
        self.directory = directory
        raw_tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        # tokenizers>=1.0 uses .compile(); 0.20.x exposes .encode_batch directly.
        self.tokenizer = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(directory / "onnx/model_quantized.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._query_cache: dict[str, "np.ndarray"] = {}

    def encode(self, texts: list[str], batch_size: int = 32):
        outputs = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            encoded = self.tokenizer.encode_batch(batch)
            id_lists = [list(item.ids) for item in encoded]
            input_ids, attention_mask = pad_and_terminate_batch(id_lists)
            token_type_ids = np.zeros_like(input_ids)
            hidden = self.session.run(
                None,
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "token_type_ids": token_type_ids,
                },
            )[0]
            cls = hidden[:, 0, :].astype(np.float32, copy=False)
            norms = np.linalg.norm(cls, axis=1, keepdims=True)
            outputs.append(cls / np.clip(norms, 1e-9, None))
        return np.vstack(outputs) if outputs else np.zeros((0, DIM), dtype=np.float32)

    def encode_query(self, text: str):
        cached = self._query_cache.get(text)
        if cached is not None:
            return cached
        vec = self.encode([text], batch_size=1)[0]
        if len(self._query_cache) > 16:
            self._query_cache.clear()
        self._query_cache[text] = vec
        return vec


def _get_encoder(data_dir: Path, configured: Path | None = None) -> _BgeEncoder | None:
    if not _DEPS_OK:
        return None
    directory = resolve_model_dir(data_dir, configured)
    if directory is None:
        return None
    enc = _ENCODERS.get(directory)
    if enc is None:
        enc = _BgeEncoder(directory)
        _ENCODERS[directory] = enc
    return enc


def sidecar_paths(db_path: Path) -> tuple[Path, Path, Path]:
    base = db_path.expanduser().absolute()
    stem = base.stem
    return (
        base.parent / f"{stem}.vectors.f16",
        base.parent / f"{stem}.vectors.idx",
        base.parent / f"{stem}.vectors.json",
    )


def _db_vector_signature(db: sqlite3.Connection) -> tuple[int, int]:
    row = db.execute("SELECT COUNT(*), COALESCE(MAX(doc_id), 0) FROM doc_vectors").fetchone()
    return int(row[0]), int(row[1])


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def rebuild_sidecar(db: sqlite3.Connection, db_path: Path) -> int:
    if not _DEPS_OK:
        return 0
    f16_path, idx_path, meta_path = sidecar_paths(db_path)
    count, max_doc_id = _db_vector_signature(db)
    if count == 0:
        for p in (f16_path, idx_path, meta_path):
            if p.exists():
                p.unlink()
        return 0
    vecs = np.empty((count, DIM), dtype=np.float16)
    idxs = np.empty((count, 2), dtype=np.int64)
    row_i = 0
    for doc_id, chunk_idx, blob in db.execute(
        "SELECT doc_id, chunk_idx, vec FROM doc_vectors ORDER BY doc_id, chunk_idx"
    ):
        arr = np.frombuffer(blob, dtype=np.float16)
        if arr.shape[0] != DIM:
            continue
        vecs[row_i] = arr
        idxs[row_i, 0] = doc_id
        idxs[row_i, 1] = chunk_idx
        row_i += 1
    vecs, idxs = vecs[:row_i], idxs[:row_i]
    _write_atomic(f16_path, vecs.tobytes())
    _write_atomic(idx_path, idxs.tobytes())
    meta = json.dumps({"count": row_i, "max_doc_id": max_doc_id, "model": MODEL_NAME, "dim": DIM}).encode()
    _write_atomic(meta_path, meta)
    return row_i


def _load_matrix(db: sqlite3.Connection, db_path: Path):
    f16_path, idx_path, meta_path = sidecar_paths(db_path)
    count, max_doc_id = _db_vector_signature(db)
    if count == 0:
        return None, None
    if f16_path.is_file() and idx_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("count") == count
                and meta.get("max_doc_id") == max_doc_id
                and meta.get("dim") == DIM
                and f16_path.stat().st_size == count * DIM * 2
                and idx_path.stat().st_size == count * 2 * 8
            ):
                vecs = np.memmap(f16_path, dtype=np.float16, mode="r", shape=(count, DIM))
                idxs = np.memmap(idx_path, dtype=np.int64, mode="r", shape=(count, 2))
                return vecs, idxs
        except (OSError, ValueError, KeyError):
            pass

    vecs = np.empty((count, DIM), dtype=np.float16)
    idxs = np.empty((count, 2), dtype=np.int64)
    row_i = 0
    for doc_id, chunk_idx, blob in db.execute(
        "SELECT doc_id, chunk_idx, vec FROM doc_vectors ORDER BY doc_id, chunk_idx"
    ):
        arr = np.frombuffer(blob, dtype=np.float16)
        if arr.shape[0] != DIM:
            continue
        vecs[row_i] = arr
        idxs[row_i, 0] = doc_id
        idxs[row_i, 1] = chunk_idx
        row_i += 1
    return vecs[:row_i], idxs[:row_i]


def embed_missing(
    db: sqlite3.Connection,
    db_path: Path,
    *,
    model_dir: Path | None = None,
    limit: int = 400,
    sources: list[str] | None = None,
    batch_size: int = 32,
    progress: bool = False,
) -> dict:
    encoder = _get_encoder(db_path.parent, model_dir)
    if encoder is None:
        return {"available": False, "embedded_docs": 0, "embedded_chunks": 0}

    where_parts = ["v.doc_id IS NULL"]
    params: list = []
    if sources:
        marks = ",".join("?" for _ in sources)
        where_parts.append(f"d.source IN ({marks})")
        params.extend(sources)
    limit_sql = "LIMIT ?" if limit and limit > 0 else ""
    if limit and limit > 0:
        params.append(limit)

    rows = db.execute(
        f"""
        SELECT d.id, d.source, d.title, d.text
        FROM docs d
        LEFT JOIN doc_vectors v ON v.doc_id = d.id AND v.chunk_idx = 0
        WHERE {' AND '.join(where_parts)}
        ORDER BY {PRIORITY_CASE_SQL} ASC, d.updated_at DESC, d.id DESC
        {limit_sql}
        """,
        params,
    ).fetchall()

    embedded_docs = 0
    embedded_chunks = 0
    pending_texts: list[str] = []
    pending_meta: list[tuple[int, int, str]] = []
    pending_doc_count = 0

    def flush() -> None:
        nonlocal embedded_docs, embedded_chunks, pending_doc_count
        if not pending_texts:
            return
        vecs = encoder.encode(pending_texts, batch_size=batch_size).astype(np.float16)
        with db:
            db.executemany(
                "INSERT OR REPLACE INTO doc_vectors(doc_id, chunk_idx, digest, vec) VALUES(?, ?, ?, ?)",
                [
                    (doc_id, chunk_idx, digest, vecs[i].tobytes())
                    for i, (doc_id, chunk_idx, digest) in enumerate(pending_meta)
                ],
            )
        embedded_docs += pending_doc_count
        embedded_chunks += len(pending_texts)
        pending_texts.clear()
        pending_meta.clear()
        pending_doc_count = 0
        if progress:
            print(f"  embedded {embedded_docs}/{len(rows)} docs ({embedded_chunks} chunks)", file=sys.stderr, flush=True)

    for row in rows:
        doc_id, source, title, text = row[0], row[1], row[2], row[3]
        digest = _content_digest(source, title, text)
        for chunk_idx, chunk_text in enumerate(chunk_document(source, title, text)):
            pending_texts.append(chunk_text)
            pending_meta.append((doc_id, chunk_idx, digest))
        pending_doc_count += 1
        if len(pending_texts) >= batch_size * 4:
            flush()
    flush()

    f16_path, idx_path, meta_path = sidecar_paths(db_path)
    need_sidecar = embedded_chunks > 0 or not (f16_path.is_file() and idx_path.is_file() and meta_path.is_file())
    if not need_sidecar:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cnt, max_id = _db_vector_signature(db)
            need_sidecar = meta.get("count") != cnt or meta.get("max_doc_id") != max_id
        except (OSError, ValueError):
            need_sidecar = True
    total_chunks = rebuild_sidecar(db, db_path) if need_sidecar else _db_vector_signature(db)[0]
    total_docs = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    covered_docs = db.execute("SELECT COUNT(DISTINCT doc_id) FROM doc_vectors").fetchone()[0]
    return {
        "available": True,
        "model": MODEL_NAME,
        "embedded_docs": embedded_docs,
        "embedded_chunks": embedded_chunks,
        "covered_docs": covered_docs,
        "total_docs": total_docs,
        "total_chunks": total_chunks,
    }


def vector_search(
    db: sqlite3.Connection,
    db_path: Path,
    query_text: str,
    *,
    model_dir: Path | None = None,
    sources: list[str] | None = None,
    limit: int = 40,
    min_sim: float = 0.35,
) -> list[dict]:
    encoder = _get_encoder(db_path.parent, model_dir)
    if encoder is None:
        return []
    vecs, idxs = _load_matrix(db, db_path)
    if vecs is None or len(vecs) == 0:
        return []

    q_input = (QUERY_PREFIX + query_text.strip()) if QUERY_PREFIX else query_text.strip()
    q_vec = encoder.encode_query(q_input)

    if sources:
        marks = ",".join("?" for _ in sources)
        allowed = np.fromiter(
            (r[0] for r in db.execute(f"SELECT id FROM docs WHERE source IN ({marks})", sources)),
            dtype=np.int64,
        )
        if allowed.size == 0:
            return []
        valid_positions = np.flatnonzero(np.isin(idxs[:, 0], allowed))
        if valid_positions.size == 0:
            return []
        scores = np.empty(valid_positions.size, dtype=np.float32)
        for i in range(0, valid_positions.size, 8192):
            pos_slice = valid_positions[i : i + 8192]
            scores[i : i + 8192] = vecs[pos_slice].astype(np.float32) @ q_vec
        k = min(valid_positions.size, max(limit * 4, 120))
        if k < valid_positions.size:
            top_local = np.argpartition(scores, -k)[-k:]
            top_local = top_local[np.argsort(scores[top_local])[::-1]]
        else:
            top_local = np.argsort(scores)[::-1]
        ranked_chunks = [
            (float(scores[loc]), int(idxs[valid_positions[loc], 0]), int(idxs[valid_positions[loc], 1]))
            for loc in top_local
            if float(scores[loc]) >= min_sim
        ]
    else:
        n = len(vecs)
        scores = np.empty(n, dtype=np.float32)
        for i in range(0, n, 8192):
            scores[i : i + 8192] = vecs[i : i + 8192].astype(np.float32) @ q_vec
        k = min(n, max(limit * 4, 160))
        if k < n:
            top_idx = np.argpartition(scores, -k)[-k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]
        ranked_chunks = [
            (float(scores[pos]), int(idxs[pos, 0]), int(idxs[pos, 1]))
            for pos in top_idx
            if float(scores[pos]) >= min_sim
        ]

    if not ranked_chunks:
        return []

    best_by_doc: dict[int, tuple[float, int]] = {}
    ordered_ids: list[int] = []
    for sim, doc_id, chunk_idx in ranked_chunks:
        if doc_id not in best_by_doc:
            best_by_doc[doc_id] = (sim, chunk_idx)
            ordered_ids.append(doc_id)
            if len(ordered_ids) >= limit:
                break

    marks = ",".join("?" for _ in ordered_ids)
    rows_by_id = {
        row["id"]: dict(row)
        for row in db.execute(
            f"SELECT id, source, source_id, title, url, updated_at, text FROM docs WHERE id IN ({marks})",
            ordered_ids,
        )
    }

    results = []
    for doc_id in ordered_ids:
        row = rows_by_id.get(doc_id)
        if not row:
            continue
        sim, chunk_idx = best_by_doc[doc_id]
        row["vector_sim"] = sim
        row["snippet"] = chunk_snippet(row["source"], row["title"], row["text"], chunk_idx)
        results.append(row)
    return results


def vector_status(db: sqlite3.Connection, db_path: Path, model_dir: Path | None = None) -> dict:
    total_docs = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    chunks, _ = _db_vector_signature(db)
    covered_docs = db.execute("SELECT COUNT(DISTINCT doc_id) FROM doc_vectors").fetchone()[0]
    f16_path, _, _ = sidecar_paths(db_path)
    resolved = resolve_model_dir(db_path.parent, model_dir)
    return {
        "available": _DEPS_OK and resolved is not None,
        "deps_installed": _DEPS_OK,
        "model": MODEL_NAME,
        "model_dir": str(resolved) if resolved else None,
        "covered_docs": covered_docs,
        "total_docs": total_docs,
        "chunks": chunks,
        "sidecar_mb": round(f16_path.stat().st_size / (1024 * 1024), 2) if f16_path.is_file() else 0.0,
    }
