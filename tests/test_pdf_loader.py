from io import BytesIO

import pytest
from pypdf import PdfReader

from app.models import PageText
from services.pdf_loader import PDFExtractionError, extract_pages


def test_pdf_roundtrip(pdf):
    texts = ["First (A)", "", r"Last \ B"]
    reader = PdfReader(BytesIO(pdf(*texts)), strict=True)
    assert [p.extract_text() for p in reader.pages] == texts


def test_page_numbers(pdf):
    assert extract_pages(pdf("One", "", "Three   words")) == [
        PageText(page=1, text="One"),
        PageText(page=3, text="Three words"),
    ]


@pytest.mark.parametrize("data", [b"", b"invalid", b"%PDF-1.4\nbroken"])
def test_invalid_pdf(data):
    with pytest.raises(PDFExtractionError):
        extract_pages(data)


def test_blank_pdf(pdf):
    with pytest.raises(PDFExtractionError, match="metin yok"):
        extract_pages(pdf("", "  "))
