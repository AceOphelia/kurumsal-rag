import pytest

from app.models import PageText
from services.chunker import chunk_pages, split_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  ", []),
        (" abc ", ["abc"]),
        ("abcde", ["abcde"]),
        ("abcdef", ["abcde", "f"]),
    ],
)
def test_boundaries(text, expected):
    assert split_text(text, 5, 0) == expected


def test_next_word_fits_exactly():
    assert split_text("one apple", 5, 0) == ["one", "apple"]


def test_whole_word_overlap():
    assert split_text("one two three", 9, 3) == ["one two", "two three"]


def test_high_overlap_makes_progress():
    words = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    chunks = split_text(" ".join(words), size=20, overlap=19)
    assert 1 < len(chunks) <= len(words)
    seen = set()
    previous = None
    for chunk in chunks:
        assert len(chunk) <= 20
        assert chunk != previous
        assert set(chunk.split()) - seen
        seen.update(chunk.split())
        previous = chunk
    assert seen == set(words)


def test_long_word_overlap():
    assert split_text("abcdefghij", size=4, overlap=1) == ["abcd", "defg", "ghij"]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("test", size, overlap)


def test_page_metadata():
    pages = [PageText(page=1, text="abcdef"), PageText(page=3, text="ghi")]
    chunks = chunk_pages(pages, "id", "a.pdf", 3, 0)
    assert [(c.page, c.chunk_index, c.text) for c in chunks] == [
        (1, 0, "abc"),
        (1, 1, "def"),
        (3, 2, "ghi"),
    ]
    assert all(c.doc_id == "id" and c.filename == "a.pdf" for c in chunks)
