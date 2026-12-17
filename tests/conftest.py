import hashlib
import math
import re

import pytest

from app.core.config import Settings
from services.llm import ExtractiveAnswerer
from services.rag_pipeline import RAGService
from services.vector_store import LanceVectorStore


class FakeEmbedder:
    def embed(self, texts):
        result = []
        for text in texts:
            vector = [0] * 64
            for word in re.findall(r"\w+", text.casefold()):
                vector[hashlib.sha256(word.encode()).digest()[0] % 64] += 1
            norm = math.hypot(*vector) or 1
            result.append([value / norm for value in vector])
        return result


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        max_upload_mb=1,
        chunk_size=24,
        chunk_overlap=0,
        top_k=4,
        table_name="chunks",
    )


@pytest.fixture
def store(tmp_path):
    return LanceVectorStore(tmp_path / "lancedb")


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def service(settings, embedder, store):
    return RAGService(settings, embedder, store, ExtractiveAnswerer())


def make_pdf(*pages):
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for text in pages:
        encoded = text.encode("cp1252").hex()
        stream = f"BT /F1 12 Tf 50 700 Td <{encoded}> Tj ET".encode()
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> "
            + f"/Contents {len(objects) + 2} 0 R >>".encode()
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")

    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(data)
    count = len(objects) + 1
    data.extend(f"xref\n0 {count}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(data)


@pytest.fixture
def pdf():
    return make_pdf
