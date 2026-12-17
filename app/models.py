"""Servisler ve API arasında paylaşılan veri modelleri."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class PageText(BaseModel):
    page: int = Field(ge=1, description="1'den başlayan sayfa numarası")
    text: str


class Chunk(BaseModel):
    doc_id: str
    filename: str
    page: int
    chunk_index: int
    text: str


class SearchHit(BaseModel):
    chunk: Chunk
    score: float  # 0-1 ilgi skoru, yüksek = daha ilgili


class Source(BaseModel):
    doc_id: str
    filename: str
    page: int
    snippet: str
    score: float


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=2000)
    ]
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    mode: str  # "llm" veya "extractive"


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
