import pytest
from fastapi.testclient import TestClient

from app.api.main import app, get_rag_service, get_settings


@pytest.fixture
def client(monkeypatch, service, settings):
    monkeypatch.setitem(app.dependency_overrides, get_rag_service, lambda: service)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("name", "data", "status"),
    [
        ("a.txt", b"text", 400),
        ("bad.pdf", b"%PDF-broken", 422),
    ],
)
def test_invalid_upload(client, name, data, status):
    assert client.post("/documents", files={"file": (name, data)}).status_code == status


def test_upload_limit(client):
    data = b"x" * (1024**2 + 1)
    assert client.post("/documents", files={"file": ("a.pdf", data)}).status_code == 413


def test_document_flow(client, pdf):
    data = pdf("Lunch", "Holiday lasts 20 days.")
    upload = client.post("/documents", files={"file": ("hr.pdf", data, "application/pdf")})
    assert upload.status_code == 201
    doc = upload.json()
    assert doc["filename"] == "hr.pdf"
    assert doc["pages"] == 2
    assert client.get("/documents").json() == [doc]
    response = client.post("/ask", json={"question": "Holiday?", "top_k": 1})
    assert response.status_code == 200
    result = response.json()
    assert result["mode"] == "extractive"
    assert "20 days. [hr.pdf, s.2]" in result["answer"]
    (source,) = result["sources"]
    assert (source["filename"], source["page"]) == ("hr.pdf", 2)
    assert client.delete(f"/documents/{doc['doc_id']}").status_code == 204
    assert client.get("/documents").json() == []


@pytest.mark.parametrize(("doc_id", "status"), [("a" * 32, 404), ("bad", 400)])
def test_delete_error(client, doc_id, status):
    assert client.delete(f"/documents/{doc_id}").status_code == status


def test_short_question(client):
    assert client.post("/ask", json={"question": "ab"}).status_code == 422


def test_whitespace_question(client):
    assert client.post("/ask", json={"question": "     "}).status_code == 422
