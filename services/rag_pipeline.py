"""Yükleme (ingest) ve soru-cevap akışını bir araya getiren servis."""

import uuid
from pathlib import PurePath

from app.core.config import Settings
from app.models import AskResponse, DocumentInfo, Source
from services.chunker import chunk_pages
from services.embedder import Embedder
from services.llm import AnswerGenerator
from services.pdf_loader import extract_pages
from services.vector_store import LanceVectorStore


class RAGService:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: LanceVectorStore,
        generator: AnswerGenerator,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._store = store
        self._generator = generator

    def ingest(self, filename: str, data: bytes) -> DocumentInfo:
        safe_name = PurePath(filename.replace("\\", "/")).name or "belge.pdf"
        pages = extract_pages(data)
        doc_id = uuid.uuid4().hex
        chunks = chunk_pages(
            pages, doc_id, safe_name, self._settings.chunk_size, self._settings.chunk_overlap
        )
        vectors = self._embedder.embed([c.text for c in chunks])
        self._store.add(chunks, vectors)
        return DocumentInfo(doc_id=doc_id, filename=safe_name, pages=len(pages), chunks=len(chunks))

    def ask(self, question: str, top_k: int | None = None) -> AskResponse:
        k = top_k or self._settings.top_k
        [query_vector] = self._embedder.embed([question])
        hits = self._store.search(query_vector, k, text=question)
        answer = self._generator.generate(question, hits)

        sources: dict[tuple[str, int], Source] = {}  # (doc_id, sayfa) -> kaynak
        for hit in hits:
            key = (hit.chunk.doc_id, hit.chunk.page)
            if key not in sources:  # aynı sayfa birden çok kez listelenmesin
                sources[key] = Source(
                    doc_id=hit.chunk.doc_id,
                    filename=hit.chunk.filename,
                    page=hit.chunk.page,
                    snippet=hit.chunk.text[:300],
                    score=round(hit.score, 4),
                )
        return AskResponse(answer=answer, sources=list(sources.values()), mode=self._generator.mode)

    def list_documents(self) -> list[DocumentInfo]:
        return self._store.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        return self._store.delete_document(doc_id)
