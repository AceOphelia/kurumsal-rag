"""Sayfa metinlerini, kaynak bilgisini (belge + sayfa) koruyarak örtüşen parçalara böler."""

from app.models import Chunk, PageText


def _words(text: str, size: int, overlap: int) -> list[str]:
    """Metni kelimelere ayırır; `size`'dan uzun kelimeleri örtüşmeli olarak keser."""
    words: list[str] = []
    step = size - overlap
    for word in text.split():
        if len(word) <= size:
            words.append(word)
        else:
            words.extend(word[i : i + size] for i in range(0, len(word) - overlap, step))
    return words


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Metni en fazla `size` karakterlik parçalara böler; kelimeler bölünmez.

    Her parça bir öncekinin son kelimelerinden en fazla `overlap` karakter içerir ve
    her zaman en az bir yeni kelime ekler; böylece tekrar eden parça üretilmez.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("size > 0 ve 0 <= overlap < size olmalı")

    chunks: list[str] = []
    current: list[str] = []
    length = 0  # " ".join(current) uzunluğu
    for word in _words(text, size, overlap):
        if current and length + 1 + len(word) > size:
            chunks.append(" ".join(current))
            # Örtüşme: son kelimelerden overlap'e sığanlar (ilk kelime hiçbir zaman taşınmaz).
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current[1:]):
                extra = len(prev) + (1 if tail else 0)
                if tail_len + extra > overlap:
                    break
                tail.insert(0, prev)
                tail_len += extra
            current, length = tail, tail_len
            while current and length + 1 + len(word) > size:
                removed = current.pop(0)
                length -= len(removed) + (1 if current else 0)
        length += len(word) + (1 if current else 0)
        current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(
    pages: list[PageText], doc_id: str, filename: str, size: int, overlap: int
) -> list[Chunk]:
    """Parçalar sayfa sınırını aşmaz; böylece her parçanın tek bir sayfa kaynağı olur."""
    chunks: list[Chunk] = []
    for page in pages:
        for piece in split_text(page.text, size, overlap):
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    filename=filename,
                    page=page.page,
                    chunk_index=len(chunks),
                    text=piece,
                )
            )
    return chunks
