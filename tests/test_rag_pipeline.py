import pytest


@pytest.mark.parametrize("name", ["../../hr.pdf", r"C:\docs\hr.pdf"])
def test_ingest_filename(service, pdf, name):
    doc = service.ingest(name, pdf("Leave policy"))
    assert doc.filename == "hr.pdf"
    assert service.list_documents() == [doc]


def test_sources(service, pdf):
    doc = service.ingest("hr.pdf", pdf("Lunch", "holiday holiday holiday holiday"))
    assert doc.chunks == 3
    result = service.ask("holiday", top_k=2)
    assert "[hr.pdf, s.2]" in result.answer
    assert [(s.filename, s.page) for s in result.sources] == [("hr.pdf", 2)]
    assert "holiday" in result.sources[0].snippet


def test_same_filename_distinct_sources(service, pdf):
    first = service.ingest("hr.pdf", pdf("holiday policy"))
    second = service.ingest("hr.pdf", pdf("holiday dates"))
    sources = service.ask("holiday", top_k=2).sources
    assert first.doc_id != second.doc_id
    assert {(s.doc_id, s.page) for s in sources} == {(first.doc_id, 1), (second.doc_id, 1)}
