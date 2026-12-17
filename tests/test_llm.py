import pytest

from app.models import Chunk, SearchHit
from services.llm import NO_ANSWER, ExtractiveAnswerer


@pytest.fixture
def hit():
    chunk = Chunk(
        doc_id="a", filename="hr.pdf", page=7, chunk_index=0, text="Yemek var. Yıllık izin 20 gün."
    )
    return SearchHit(chunk=chunk, score=1)


def test_citation(hit):
    answer = ExtractiveAnswerer().generate("Yıllık izin?", [hit])
    assert answer == "- Yıllık izin 20 gün. [hr.pdf, s.7]"


def test_no_answer(hit):
    for hits in ([], [hit]):
        assert ExtractiveAnswerer().generate("Servis nerede?", hits) == NO_ANSWER


def test_inflected_words(hit):
    sentence = "Şifreler 90 günde bir değiştirilmelidir."
    hit.chunk.text = f"Yemek var. {sentence}"
    answer = ExtractiveAnswerer().generate("Şifre ne sıklıkla değişir?", [hit])
    assert answer == f"- {sentence} [hr.pdf, s.7]"


def test_turkish_uppercase(hit):
    assert ExtractiveAnswerer().generate("İZİN", [hit]) == "- Yıllık izin 20 gün. [hr.pdf, s.7]"
