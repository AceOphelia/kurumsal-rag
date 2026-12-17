# Kurumsal Doküman Soru-Cevap Sistemi (RAG)

PDF belgelerinizi yükleyin, doğal dilde soru sorun; sistem cevabı **hangi belgenin hangi sayfasından** bulduğunu kaynak göstererek verir. API anahtarı olmadan da çalışır.

![CI](https://github.com/AceOphelia/kurumsal-rag/actions/workflows/ci.yml/badge.svg)

## Özellikler

- **Kaynak gösteren cevaplar:** her cevap `[dosya.pdf, s.3]` biçiminde atıf ve ilgili pasajlarla döner.
- **Hibrit arama:** vektör benzerliği + Türkçe kök bulma (stemming) yapan tam metin (BM25) araması, LanceDB içinde birleşik.
- **Sağlayıcıdan bağımsız LLM:** OpenAI uyumlu her uç nokta (OpenAI, Groq, Ollama…). Anahtar yoksa **extractive mod** soruya en uygun cümleleri kaynağıyla döndürür.
- **Tamamen yerel embedding:** `fastembed` (ONNX, CPU); PyTorch gerekmez.
- **Sunucusuz kalıcı depolama:** LanceDB, `data/` klasöründe.
- **Test edilebilir mimari:** embedder, vektör deposu ve cevap üretici FastAPI bağımlılık enjeksiyonuyla değiştirilebilir; testler internetsiz ve saniyenin altında çalışır.

## Mimari

```
Streamlit UI ──HTTP──▶ FastAPI (app/api)
                          │
                          ▼
                    RAGService (services/rag_pipeline.py)
        ┌─────────────┬───┴─────────┬──────────────────┐
   pdf_loader      chunker      embedder         vector_store        llm
   (pypdf,        (sayfa       (fastembed)      (LanceDB hibrit)   (OpenAI uyumlu
   sayfa bazlı)   sınırlı)                                          / extractive)
```

**Yükleme:** PDF → sayfa sayfa metin → sayfa sınırını aşmayan, örtüşen parçalar (her parça `belge + sayfa` bilgisini taşır) → embedding → LanceDB + tam metin indeksi.
**Soru:** soru → embedding + anahtar kelime → hibrit arama (en ilgili k parça) → LLM veya extractive cevap → tekilleştirilmiş kaynak listesi.

```
app/
  api/main.py          FastAPI uç noktaları ve bağımlılıklar
  ui/streamlit_app.py  Streamlit arayüzü
  core/config.py       pydantic-settings ayarları (RAG_ önekli ortam değişkenleri)
  models.py            Paylaşılan Pydantic şemaları
services/
  pdf_loader.py  chunker.py  embedder.py  vector_store.py  llm.py  rag_pipeline.py
tests/             pytest birim ve API testleri
```

## Kurulum ve çalıştırma

Gereksinim: Python 3.12+ ve [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env          # isteğe bağlı: LLM anahtarı vb.

uv run uvicorn app.api.main:app --reload          # API: http://localhost:8000/docs
uv run streamlit run app/ui/streamlit_app.py      # Arayüz: http://localhost:8501
```

İlk yüklemede embedding modeli (~220 MB) bir kez indirilir.

## API

| Yöntem | Yol | Açıklama |
|---|---|---|
| `GET` | `/health` | Sağlık kontrolü |
| `POST` | `/documents` | PDF yükle (multipart `file`) → `201` belge bilgisi |
| `GET` | `/documents` | Yüklü belgeleri listele |
| `DELETE` | `/documents/{doc_id}` | Belgeyi sil → `204` |
| `POST` | `/ask` | `{"question": "...", "top_k": 4}` → cevap + kaynaklar |

Örnek cevap:

```json
{
  "answer": "- Mesai saatleri 09:00 ile 18:00 arasındadır. [ik.pdf, s.2]",
  "sources": [{"doc_id": "0e02…", "filename": "ik.pdf", "page": 2, "snippet": "Mesai saatleri…", "score": 1.0}],
  "mode": "extractive"
}
```

Hata kodları: PDF olmayan dosya `400`, okunamayan/metinsiz PDF `422`, boyut sınırı aşımı `413`, olmayan belge `404`.

## Testler ve kalite

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

GitHub Actions her push'ta Ubuntu ve Windows üzerinde lint ve testleri çalıştırır.

## Tasarım kararları

- **Neden hibrit arama?** Küçük çok dilli embedding modeli Türkçe soru-pasaj eşleşmesinde tek başına zayıf kaldı (ör. "Yıllık izin kaç gün?" sorusunda şifre politikası pasajı üstte çıktı). Türkçe kök bulmalı BM25 ile doğrusal birleştirme (vektör ağırlığı 0.3) örnek sorularda doğru sayfayı ilk sıraya getirdi.
- **Neden parçalar sayfa sınırını aşmıyor?** Her parçanın tek bir sayfa kaynağı olması, atıfların her zaman doğru olmasını garanti eder.
- **Neden `pypdf`?** Saf Python ve BSD lisanslı; `pymupdf` AGPL lisanslıdır.

## Bilinen sınırlar

- Kimlik doğrulama yoktur; tek kullanıcılı/demo kullanım içindir. Üretimde API'nin önüne kimlik doğrulama ve belge bazlı yetkilendirme eklenmelidir.
- Taranmış (görüntü) PDF'ler için OCR yoktur.
- Yükleme boyut sınırı uygulama katmanındadır; üretimde ters vekil (proxy) ile istek gövdesi de sınırlandırılmalıdır.
- Tam metin indeksi her yüklemede yeniden kurulur ve belge listesi tablo taranarak çıkarılır; bu, binlerce belgeye kadar uygundur.
- Embedding modeli değiştirilirse `data/` klasörü silinip belgeler yeniden yüklenmelidir.

## Lisans

MIT — bkz. [LICENSE](LICENSE)
