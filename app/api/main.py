"""FastAPI uygulaması: belge yükleme, listeleme, silme ve soru sorma uç noktaları."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.models import AskRequest, AskResponse, DocumentInfo
from services.embedder import FastEmbedEmbedder
from services.llm import AnswerGenerator, ExtractiveAnswerer, OpenAICompatibleLLM
from services.pdf_loader import PDFExtractionError
from services.rag_pipeline import RAGService
from services.vector_store import LanceVectorStore

app = FastAPI(
    title="Kurumsal Doküman Soru-Cevap (RAG)",
    version="0.1.0",
    description="PDF yükleyin, soru sorun; cevaplar belge ve sayfa kaynağıyla döner.",
)


def build_generator(settings: Settings) -> AnswerGenerator:
    if settings.llm_api_key:
        return OpenAICompatibleLLM(
            api_key=settings.llm_api_key.get_secret_value(),
            model=settings.llm_model,
            base_url=settings.llm_base_url,
        )
    return ExtractiveAnswerer()


@lru_cache
def get_rag_service() -> RAGService:
    settings = get_settings()
    return RAGService(
        settings=settings,
        embedder=FastEmbedEmbedder(settings.embedding_model),
        store=LanceVectorStore(settings.data_dir / "lancedb", settings.table_name),
        generator=build_generator(settings),
    )


Service = Annotated[RAGService, Depends(get_rag_service)]
AppSettings = Annotated[Settings, Depends(get_settings)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", response_model=DocumentInfo, status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile, service: Service, settings: AppSettings):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Yalnızca PDF dosyaları kabul edilir")

    # Sınırın bir bayt fazlasını oku: tüm dosyayı belleğe almadan boyutu denetler.
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"Dosya {settings.max_upload_mb} MB sınırını aşıyor"
        )
    try:
        # Ağır işi (PDF + embedding) olay döngüsünü kilitlemeden thread'de çalıştır.
        return await run_in_threadpool(service.ingest, file.filename, data)
    except PDFExtractionError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents(service: Service):
    return service.list_documents()


@app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: str, service: Service) -> None:
    try:
        deleted = service.delete_document(doc_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Belge bulunamadı")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, service: Service):
    return service.ask(request.question, request.top_k)
