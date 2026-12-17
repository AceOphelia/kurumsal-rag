"""LanceDB tabanlı, diskte kalıcı vektör deposu (vektör + tam metin hibrit arama)."""

import re
from datetime import timedelta
from pathlib import Path
from threading import Lock

import lancedb
import pyarrow as pa
from lancedb.index import FTS
from lancedb.rerankers import LinearCombinationReranker

from app.models import Chunk, DocumentInfo, SearchHit

_DOC_ID = re.compile(r"^[0-9a-f]{32}$")
_HAS_WORD = re.compile(r"\w")

# Hibrit skorda vektör benzerliğinin ağırlığı (kalanı tam metin/BM25). Küçük çok dilli
# embedding modeli Türkçe soru-pasaj eşleşmesinde zayıf kaldığı için anahtar kelime
# eşleşmesine daha fazla ağırlık verilir; Türkçe örnek sorularla ayarlandı.
VECTOR_WEIGHT = 0.3
_FTS_CONFIG = FTS(language="Turkish", stem=True, ascii_folding=True, remove_stop_words=False)


def _check_doc_id(doc_id: str) -> str:
    # Filtre ifadesine girecek değeri katı biçimde doğrula (enjeksiyonu engeller).
    if not _DOC_ID.fullmatch(doc_id):
        raise ValueError("Geçersiz doc_id")
    return doc_id


class LanceVectorStore:
    def __init__(self, path: Path, table_name: str = "chunks") -> None:
        path.mkdir(parents=True, exist_ok=True)
        # timedelta(0): her okuma diskteki son sürümü görür (başka süreçlerin yazdıkları dahil).
        self._db = lancedb.connect(str(path), read_consistency_interval=timedelta(0))
        self._table_name = table_name
        self._lock = Lock()  # tüm tablo erişimi bu kilitle sıralanır
        self._table: lancedb.table.Table | None = None

    def _get_table(self):
        """Kilit altında çağrılır. Tablo henüz yoksa her çağrıda yeniden bakılır."""
        if self._table is None and self._db.table_exists([self._table_name]):
            self._table = self._db.open_table(self._table_name)
            if self._table.count_rows() and not any(
                i.columns == ["text"] for i in self._table.list_indices()
            ):
                self._build_fts()  # FTS indeksi olmayan eski tablolar için
        return self._table

    def _build_fts(self) -> None:
        # Tam metin indeksini yeniden kur (yeni satırlar dahil); küçük ölçekte ucuzdur.
        self._table.create_index("text", config=_FTS_CONFIG, replace=True)

    @staticmethod
    def _schema(dim: int) -> pa.Schema:
        return pa.schema(
            [
                pa.field("vector", pa.list_(pa.float32(), dim)),
                pa.field("doc_id", pa.string()),
                pa.field("filename", pa.string()),
                pa.field("page", pa.int32()),
                pa.field("chunk_index", pa.int32()),
                pa.field("text", pa.string()),
            ]
        )

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks ve vectors aynı uzunlukta olmalı")
        if not chunks:
            return
        rows = [{"vector": v, **c.model_dump()} for c, v in zip(chunks, vectors, strict=True)]
        with self._lock:
            if self._get_table() is None:
                self._table = self._db.create_table(
                    self._table_name, schema=self._schema(len(vectors[0])), exist_ok=True
                )
            self._table.add(rows)
            self._build_fts()

    def search(self, vector: list[float], k: int, text: str | None = None) -> list[SearchHit]:
        """`text` verilirse hibrit (vektör + tam metin) arama, yoksa yalnızca vektör araması.

        Skor 0-1 arasıdır; yüksek = daha ilgili.
        """
        with self._lock:
            return self._search(vector, k, text)

    def _search(self, vector: list[float], k: int, text: str | None) -> list[SearchHit]:
        table = self._get_table()
        if table is None or table.count_rows() == 0:
            return []
        if text and _HAS_WORD.search(text):
            rows = (
                table.search(query_type="hybrid")
                .vector(vector)
                .text(text)
                .distance_type("cosine")
                .rerank(LinearCombinationReranker(weight=VECTOR_WEIGHT))
                .limit(k)
                .to_list()
            )
            scores = [float(row["_relevance_score"]) for row in rows]
        else:
            rows = table.search(vector).distance_type("cosine").limit(k).to_list()
            # Kosinüs uzaklığı 0-2 aralığında; 0-1 skora çevir.
            scores = [(2.0 - float(row["_distance"])) / 2.0 for row in rows]
        return [
            SearchHit(chunk=Chunk(**{f: row[f] for f in Chunk.model_fields}), score=score)
            for row, score in zip(rows, scores, strict=True)
        ]

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            table = self._get_table()
            if table is None:
                return []
            data = table.to_arrow().select(["doc_id", "filename", "page"]).to_pylist()
        docs: dict[str, dict] = {}
        for row in data:
            info = docs.setdefault(
                row["doc_id"], {"filename": row["filename"], "pages": set(), "chunks": 0}
            )
            info["pages"].add(row["page"])
            info["chunks"] += 1
        return [
            DocumentInfo(
                doc_id=doc_id, filename=d["filename"], pages=len(d["pages"]), chunks=d["chunks"]
            )
            for doc_id, d in sorted(docs.items(), key=lambda item: item[1]["filename"])
        ]

    def delete_document(self, doc_id: str) -> bool:
        """Belgeyi siler; belge yoksa False döner."""
        _check_doc_id(doc_id)
        with self._lock:
            table = self._get_table()
            if table is None:
                return False
            where = f"doc_id = '{doc_id}'"
            if table.count_rows(where) == 0:
                return False
            table.delete(where)
            return True
