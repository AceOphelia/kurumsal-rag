import pytest

from app.models import Chunk, DocumentInfo
from services.vector_store import LanceVectorStore


@pytest.mark.parametrize("operation", ["search", "list_documents"])
def test_reader_sees_late_table_creation(store, tmp_path, embedder, operation):
    reader = LanceVectorStore(tmp_path / "lancedb")
    chunk = Chunk(doc_id="a" * 32, filename="a.pdf", page=1, chunk_index=0, text="lunch")
    vectors = embedder.embed([chunk.text])
    store.add([chunk], vectors)
    if operation == "search":
        (hit,) = reader.search(vectors[0], 1)
        assert hit.chunk == chunk
    else:
        (doc,) = reader.list_documents()
        assert doc.doc_id == chunk.doc_id


def test_store_lifecycle(store, embedder):
    doc_id = "a" * 32
    chunks = [
        Chunk(doc_id=doc_id, filename="a.pdf", page=i + 1, chunk_index=i, text=text)
        for i, text in enumerate(["lunch", "holiday"])
    ]
    vectors = embedder.embed([c.text for c in chunks])
    assert store.search(vectors[1], 1) == []
    store.add(chunks, vectors)
    assert store.list_documents() == [
        DocumentInfo(doc_id=doc_id, filename="a.pdf", pages=2, chunks=2)
    ]
    (hit,) = store.search(vectors[1], 1)
    assert hit.chunk == chunks[1]
    assert hit.score == pytest.approx(1)
    assert store.delete_document(doc_id)
    assert not store.delete_document(doc_id)
    assert store.list_documents() == []
    assert store.search(vectors[1], 1) == []


@pytest.mark.parametrize("doc_id", ["", "a" * 31, "z" * 32, "a" * 33])
def test_invalid_id(store, doc_id):
    with pytest.raises(ValueError, match="doc_id"):
        store.delete_document(doc_id)


def test_vector_count(store):
    with pytest.raises(ValueError):
        store.add([], [[1.0]])


def test_hybrid_search_after_add_and_delete(store, embedder):
    other = Chunk(doc_id="a" * 32, filename="a.pdf", page=1, chunk_index=0, text="Yemek")
    target = Chunk(
        doc_id="b" * 32,
        filename="b.pdf",
        page=1,
        chunk_index=0,
        text="Şifreler 90 günde değiştirilir",
    )
    query = "Şifre ne zaman değişir"
    vector, unrelated = embedder.embed(["lunch", "holiday"])
    store.add([other], [vector])
    assert store.search(vector, 2, text=query)[0].chunk == other
    store.add([target], [unrelated])

    hits = store.search(vector, 2, text=query)
    assert hits[0].chunk == target
    assert all(0 <= hit.score <= 1 for hit in hits)
    assert store.delete_document(target.doc_id)
    assert [hit.chunk for hit in store.search(vector, 2, text=query)] == [other]


def test_wordless_query_uses_vector_search(store, embedder):
    chunk = Chunk(doc_id="a" * 32, filename="a.pdf", page=1, chunk_index=0, text="lunch")
    vectors = embedder.embed([chunk.text])
    store.add([chunk], vectors)
    assert store.search(vectors[0], 1, text="???") == store.search(vectors[0], 1)
