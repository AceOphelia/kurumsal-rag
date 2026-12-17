"""Streamlit arayüzü: backend'e yalnızca HTTP üzerinden bağlanır.

Çalıştırma: uv run streamlit run app/ui/streamlit_app.py
"""

import httpx
import streamlit as st

from app.core.config import get_settings

API_URL = get_settings().api_url.rstrip("/")

st.set_page_config(page_title="Kurumsal Doküman Soru-Cevap", page_icon="📄", layout="wide")
st.title("📄 Kurumsal Doküman Soru-Cevap")


def api(method: str, path: str, **kwargs) -> httpx.Response | None:
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=300, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"Backend'e ulaşılamadı ({API_URL}): {exc}")
        return None
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"Hata {response.status_code}: {detail}")
        return None
    return response


with st.sidebar:
    st.header("Belgeler")
    uploaded = st.file_uploader("PDF yükle", type=["pdf"])
    if uploaded and st.button("Yükle ve indeksle", type="primary"):
        with st.spinner("Metin çıkarılıyor ve indeksleniyor..."):
            files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
            if (resp := api("POST", "/documents", files=files)) is not None:
                info = resp.json()
                st.success(f"{info['filename']}: {info['pages']} sayfa, {info['chunks']} parça")

    if (resp := api("GET", "/documents")) is not None:
        docs = resp.json()
        if not docs:
            st.caption("Henüz belge yok.")
        for doc in docs:
            col1, col2 = st.columns([4, 1])
            col1.write(f"**{doc['filename']}** · {doc['pages']} sayfa")
            deleted = col2.button("🗑", key=doc["doc_id"], help="Sil")
            if deleted and api("DELETE", f"/documents/{doc['doc_id']}") is not None:
                st.rerun()

question = st.text_input("Sorunuz", placeholder="Örn. Yıllık izin hakkı kaç gün?")
top_k = st.slider("Kullanılacak parça sayısı", 1, 10, 4)

if st.button("Sor", disabled=len(question.strip()) < 3):
    with st.spinner("Cevap aranıyor..."):
        resp = api("POST", "/ask", json={"question": question, "top_k": top_k})
    if resp is not None:
        result = resp.json()
        st.subheader("Cevap")
        st.markdown(result["answer"])
        st.caption(f"Mod: {result['mode']}")
        if result["sources"]:
            st.subheader("Kaynaklar")
            for src in result["sources"]:
                with st.expander(
                    f"{src['filename']} · s.{src['page']} (ilgi {src['score']:.2f})"
                ):
                    st.write(src["snippet"])
