"""PDF'ten sayfa bazında metin çıkarma."""

import io

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.models import PageText


class PDFExtractionError(ValueError):
    """PDF okunamadığında veya içinde metin bulunmadığında fırlatılır."""


def extract_pages(data: bytes) -> list[PageText]:
    """Her sayfanın metnini döndürür; boş sayfalar atlanır, sayfa numaraları korunur."""
    if not data.startswith(b"%PDF"):
        raise PDFExtractionError("Dosya geçerli bir PDF değil")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise PDFExtractionError("Şifreli PDF'ler desteklenmiyor")
        pages = [
            PageText(page=number, text=text)
            for number, page in enumerate(reader.pages, start=1)
            if (text := _normalize(page.extract_text() or ""))
        ]
    except PDFExtractionError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise PDFExtractionError(f"PDF okunamadı: {exc}") from exc

    if not pages:
        raise PDFExtractionError("PDF'te çıkarılabilir metin yok (taranmış belge olabilir)")
    return pages


def _normalize(text: str) -> str:
    return " ".join(text.split())
