from pathlib import Path
import pytest

from mentat.store import connect, upsert_doc
from mentat.vectors import (
    DIM,
    SEP_TOKEN_ID,
    chunk_document,
    embed_missing,
    neural_available,
    pad_and_terminate_batch,
    rebuild_sidecar,
    sidecar_paths,
    vector_search,
)


def test_h2_markdown_section_chunking_covers_all_sections():
    doc = (
        "# Reference Digest\n\nIntro line.\n\n"
        "## 1. Auth Flow\n" + ("Cognito token verification details. " * 20) + "\n\n"
        "## 2. Billing\n" + ("Stripe webhook idempotency notes. " * 20) + "\n\n"
        "## 3. PDF Forms\n" + ("Tax ID hyphen formatting bug details. " * 20)
    )
    chunks = chunk_document("memory", "Reference Digest", doc)
    assert len(chunks) >= 4
    joined = "\n".join(chunks)
    assert "Auth Flow" in joined
    assert "Billing" in joined
    assert "Tax ID hyphen formatting bug" in joined


def test_pad_and_terminate_preserves_sep_token_on_truncation():
    np = pytest.importorskip("numpy")
    long_seq = [101] + list(range(1000, 1400)) + [SEP_TOKEN_ID]
    short_seq = [101, 2000, 2001, SEP_TOKEN_ID]
    input_ids, mask = pad_and_terminate_batch([long_seq, short_seq], max_tokens=256)
    assert input_ids.shape == (2, 256)
    assert int(input_ids[0, 255]) == SEP_TOKEN_ID
    assert int(mask[0].sum()) == 256
    assert int(input_ids[1, 3]) == SEP_TOKEN_ID
    assert int(mask[1].sum()) == 4
    assert int(input_ids[1, 4]) == 0


def test_sidecar_rebuild_and_delete_trigger(tmp_path: Path):
    np = pytest.importorskip("numpy")
    db_path = tmp_path / "mentat.sqlite3"
    with connect(db_path, write=True) as db:
        upsert_doc(db, "m:1", "memory", "1", "Doc 1", "hello world", "file:///1.md", "2026-12-20T00:00:00Z")
        doc_id = db.execute("SELECT id FROM docs WHERE source_id='1'").fetchone()[0]
        vec = np.ones(DIM, dtype=np.float16)
        db.execute(
            "INSERT INTO doc_vectors(doc_id, chunk_idx, digest, vec) VALUES(?, 0, 'abc', ?)",
            (doc_id, vec.tobytes()),
        )
        db.commit()

        count = rebuild_sidecar(db, db_path)
        assert count == 1
        f16_path, idx_path, meta_path = sidecar_paths(db_path)
        assert f16_path.is_file() and idx_path.is_file() and meta_path.is_file()

        # Deleting doc must cascade-delete its vector via SQLite trigger.
        db.execute("DELETE FROM docs WHERE id=?", (doc_id,))
        db.commit()
        assert db.execute("SELECT COUNT(*) FROM doc_vectors").fetchone()[0] == 0


def test_end_to_end_neural_semantic_search_when_model_present(tmp_path: Path):
    if not neural_available(tmp_path):
        pytest.skip("local ONNX bge-base-en-v1.5 model not installed")

    db_path = tmp_path / "mentat.sqlite3"
    with connect(db_path, write=True) as db:
        upsert_doc(
            db,
            "m:pdf",
            "memory",
            "pdf",
            "PDF Form Rendering Bug",
            "Custom field casting stripped hyphens from SSN and EIN taxpayer identification numbers on generated PDF forms.",
            "file:///pdf.md",
            "2026-12-20T00:00:00Z",
        )
        upsert_doc(
            db,
            "m:bread",
            "memory",
            "bread",
            "Sourdough Baking Notes",
            "Use 78 percent hydration and preheat the Dutch oven to 500F for crispy crust.",
            "file:///bread.md",
            "2026-12-20T00:00:00Z",
        )
        db.commit()

        stats = embed_missing(db, db_path, limit=10)
        assert stats["embedded_docs"] == 2
        filtered = vector_search(db, db_path, "federal tax ID broken on court forms", limit=2)
        assert filtered[0]["source_id"] == "pdf"
        all_hits = vector_search(db, db_path, "federal tax ID broken on court forms", limit=2, min_sim=0.0)
        assert all_hits[0]["source_id"] == "pdf"
        assert all_hits[0]["vector_sim"] > all_hits[1]["vector_sim"] + 0.15
