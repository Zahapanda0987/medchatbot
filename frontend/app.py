import os
import requests
import streamlit as st

import utils.transport
import utils.session
API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(
    page_title="MedInfoNaija",
    page_icon="💊",
    layout="wide",
)


def api_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.json()
    except requests.RequestException as e:
        return {"status": "error", "detail": str(e)}


def api_search(query: str, top_k: int = 5, threshold: float = 0.35):
    r = requests.post(
        f"{API_BASE}/search",
        json={"query": query, "top_k": top_k, "threshold": threshold},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def api_ocr(file_bytes, threshold: float = 0.35):
    r = requests.post(
        f"{API_BASE}/ocr",
        files={"file": ("image.jpg", file_bytes, "image/jpeg")},
        data={"threshold": threshold},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def render_drug_card(drug: dict):
    score = drug.get("confidence", 0)
    pct = int(score * 100)

    with st.container():
        cols = st.columns([1, 4])
        with cols[0]:
            st.markdown(f"### 💊")
        with cols[1]:
            st.markdown(f"**{drug['brand_name']}** — *{drug['generic_name']}*")
            st.caption(f"NAFDAC: {drug.get('nafdac_number', 'N/A')}  |  Confidence: {pct}%")

        st.markdown(f"**Indications:** {drug.get('indications', 'N/A')}")
        st.markdown(f"**Dosage:** {drug.get('dosage', 'N/A')}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Side Effects:** {drug.get('side_effects', 'N/A')}")
        with c2:
            st.markdown(f"**Contraindications:** {drug.get('contraindications', 'N/A')}")
        st.markdown(f"**Storage:** {drug.get('storage', 'N/A')}")
        st.divider()


st.markdown(
    "<h1 style='text-align:center'>💊 MedInfoNaija</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center; color:#64748b;'>NAFDAC-Approved Drug Information System</p>",
    unsafe_allow_html=True,
)

health = api_health()
if health.get("status") != "ok":
    st.error(f"Cannot reach backend at {API_BASE} — {health.get('detail', 'unknown error')}")
    st.info("Make sure the backend is running: `uvicorn backend.main:app`")
    st.stop()

st.success(f"Backend connected — {health.get('drug_count', 0)} drugs loaded | Model: {health['model']}")

tab_search, tab_image = st.tabs(["🔍 Text Search", "📸 Image / OCR"])

with tab_search:
    query = st.text_input("Search by symptom, condition, or drug name:", placeholder='e.g. "malaria", "fever", "high blood pressure"')
    c1, c2 = st.columns([3, 1])
    with c2:
        threshold = st.slider("Min similarity", 0.1, 0.9, 0.35, 0.05)
    with c1:
        search = st.button("🔍 Search", use_container_width=True)

    if search and query:
        with st.spinner("Searching..."):
            try:
                data = api_search(query, threshold=threshold)
                st.caption(f"{len(data['results'])} result(s) in {data['elapsed']}s")
                for drug in data["results"]:
                    render_drug_card(drug)
                if not data["results"]:
                    st.info("No matches above threshold. Try lowering the similarity slider or rephrasing.")
            except requests.RequestException as e:
                st.error(f"Search failed: {e}")

with tab_image:
    uploaded = st.file_uploader("Upload a prescription or drug label", type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"])
    if uploaded:
        st.image(uploaded, width=300)
        with st.spinner("Running OCR + search..."):
            try:
                data = api_ocr(uploaded.read(), threshold=0.30)
                if data.get("ocr_text"):
                    with st.expander(f"📝 OCR extracted text ({len(data['ocr_text'])} chars)"):
                        st.code(data["ocr_text"])
                if data.get("results"):
                    st.caption(f"{len(data['results'])} drug(s) matched in {data['elapsed']}s")
                    for drug in data["results"]:
                        render_drug_card(drug)
                else:
                    msg = data.get("error", "No drugs matched the extracted text.")
                    st.warning(msg)
            except requests.RequestException as e:
                st.error(f"OCR search failed: {e}")
