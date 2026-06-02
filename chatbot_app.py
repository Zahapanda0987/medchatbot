import streamlit as st
import pandas as pd
import numpy as np
import faiss
import re
import datetime
import os
import time

from sentence_transformers import SentenceTransformer
from PIL import Image
import pytesseract
import cv2


# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedInfoNaija",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CUSTOM CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

.main { background-color: #060d14; }
.block-container { padding-top: 1.5rem; max-width: 900px; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

.header-brand {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #0ea5e9, #a5b4fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
    margin-bottom: 0.1rem;
}

.header-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    color: #3a6080;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
}

.drug-card {
    background: #0f1923;
    border: 1px solid #1e3a52;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}

.drug-name {
    font-family: 'Syne', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: #e2f0ff;
    margin-bottom: 0.2rem;
}

.drug-generic {
    font-size: 0.78rem;
    color: #607d9b;
    margin-bottom: 0.8rem;
    font-family: 'IBM Plex Mono', monospace;
}

.drug-field-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #0ea5e9;
    margin-bottom: 0.2rem;
    margin-top: 0.6rem;
}

.drug-field-value {
    font-size: 0.85rem;
    color: #b8d0e8;
    line-height: 1.6;
}

.nafdac-badge {
    display: inline-block;
    background: #0ea5e915;
    color: #0ea5e9;
    border: 1px solid #0ea5e940;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 500;
}

.confidence-high {
    display: inline-block;
    background: #22c55e15;
    color: #22c55e;
    border: 1px solid #22c55e40;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 700;
    margin-left: 8px;
}

.confidence-moderate {
    display: inline-block;
    background: #f59e0b15;
    color: #f59e0b;
    border: 1px solid #f59e0b40;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 700;
    margin-left: 8px;
}

.confidence-low {
    display: inline-block;
    background: #ef444415;
    color: #ef4444;
    border: 1px solid #ef444440;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 700;
    margin-left: 8px;
}

.ocr-box {
    background: #081420;
    border: 1px solid #0ea5e930;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    color: #0ea5e9;
    margin: 0.5rem 0;
}

.disclaimer-box {
    background: #0a1520;
    border: 1px solid #f59e0b30;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-top: 1.5rem;
    font-size: 0.78rem;
    color: #9ca3af;
    line-height: 1.6;
}

.stat-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1rem;
}

.stat-chip {
    background: #0a1520;
    border: 1px solid #1e3a52;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 0.75rem;
    color: #607d9b;
    font-family: 'IBM Plex Mono', monospace;
}

.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
}

.stTextInput > div > div > input {
    background: #0a1520 !important;
    border: 1px solid #1e3a52 !important;
    border-radius: 10px !important;
    color: #e2f0ff !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}

.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #3a6080;
    margin-bottom: 0.6rem;
}

.no-results {
    text-align: center;
    padding: 2.5rem;
    background: #0a1520;
    border: 1px dashed #1e3a52;
    border-radius: 14px;
    color: #607d9b;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# ─── LOAD MODEL & BUILD FAISS INDEX (cached) ─────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load Sentence Transformer model — runs once, cached across sessions."""
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def load_database():
    """Load CSV and build FAISS index — runs once, cached across sessions."""
    csv_path = os.path.join(os.path.dirname(__file__), "mock_drugs.csv")
    df = pd.read_csv(csv_path)

    # Ensure search_text column exists
    if "search_text" not in df.columns:
        df["search_text"] = (
            df["brand_name"].fillna("") + " " +
            df["generic_name"].fillna("") + " " +
            df["indications"].fillna("") + " " +
            df["category"].fillna("")
        )

    model = load_model()
    texts = df["search_text"].tolist()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")

    # Build flat inner-product index (cosine sim on normalized vectors)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return df, index, embeddings


# ─── SEARCH FUNCTION ──────────────────────────────────────────────────────────
def semantic_search(query: str, df: pd.DataFrame, index, model, top_k: int = 5, threshold: float = 0.4):
    """Encode query and return top_k results above similarity threshold."""
    query = query.strip()
    if not query:
        return []

    q_embedding = model.encode([query], normalize_embeddings=True)
    q_embedding = np.array(q_embedding, dtype="float32")

    scores, indices = index.search(q_embedding, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if score >= threshold:
            row = df.iloc[idx].to_dict()
            row["confidence"] = float(score)
            results.append(row)

    return results


# ─── OCR PREPROCESSING ────────────────────────────────────────────────────────
def preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """Apply OpenCV preprocessing to improve OCR accuracy."""
    # Convert PIL to OpenCV
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # Resize if too small
    h, w = img_cv.shape[:2]
    if w < 1000:
        scale = 1000 / w
        img_cv = cv2.resize(img_cv, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Convert to grayscale
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive threshold for better text isolation
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Convert back to PIL
    return Image.fromarray(thresh)


def extract_text_from_image(image: Image.Image) -> str:
    """Run Tesseract OCR on preprocessed image."""
    try:
        processed = preprocess_image_for_ocr(image)
        custom_config = r"--oem 3 --psm 6"
        raw_text = pytesseract.image_to_string(processed, config=custom_config)
        # Clean extracted text
        text = re.sub(r"[^\w\s,.()\-/]", " ", raw_text)
        text = re.sub(r"\s+", " ", text).strip()
        return text
    except Exception as e:
        return f"OCR error: {str(e)}"


# ─── CONFIDENCE BADGE HTML ────────────────────────────────────────────────────
def confidence_badge(score: float) -> str:
    pct = int(score * 100)
    if pct >= 70:
        return f'<span class="confidence-high">▲ {pct}% High</span>'
    elif pct >= 45:
        return f'<span class="confidence-moderate">◆ {pct}% Moderate</span>'
    else:
        return f'<span class="confidence-low">▼ {pct}% Low</span>'


# ─── RENDER DRUG CARD ─────────────────────────────────────────────────────────
def render_drug_card(drug: dict):
    score = drug.get("confidence", 0)
    badge = confidence_badge(score)
    nafdac = drug.get("nafdac_number", "N/A")
    category = drug.get("category", "")

    html = f"""
    <div class="drug-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:4px;">
            <div>
                <div class="drug-name">💊 {drug['brand_name']}</div>
                <div class="drug-generic">{drug['generic_name']} · {category}</div>
            </div>
            <div style="text-align:right;">
                <span class="nafdac-badge">{nafdac}</span>
                {badge}
            </div>
        </div>
        <div style="height:1px; background:#1e3a52; margin:10px 0;"></div>

        <div class="drug-field-label">📋 Indications</div>
        <div class="drug-field-value">{drug.get('indications', 'N/A')}</div>

        <div class="drug-field-label">💉 Dosage</div>
        <div class="drug-field-value">{drug.get('dosage', 'N/A')}</div>

        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:8px;">
            <div>
                <div class="drug-field-label">⚠️ Side Effects</div>
                <div class="drug-field-value">{drug.get('side_effects', 'N/A')}</div>
            </div>
            <div>
                <div class="drug-field-label">🚫 Contraindications</div>
                <div class="drug-field-value">{drug.get('contraindications', 'N/A')}</div>
            </div>
        </div>

        <div class="drug-field-label">📦 Storage</div>
        <div class="drug-field-value">{drug.get('storage', 'N/A')}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


# ─── SESSION STATE ────────────────────────────────────────────────────────────
if "search_history" not in st.session_state:
    st.session_state.search_history = []
if "last_results" not in st.session_state:
    st.session_state.last_results = []
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "ocr_text" not in st.session_state:
    st.session_state.ocr_text = ""


# ─── HEADER ───────────────────────────────────────────────────────────────────
st.markdown('<div class="header-brand">🏥 MedInfoNaija</div>', unsafe_allow_html=True)
st.markdown('<div class="header-sub">NAFDAC-Approved Drug Information System · Nigeria</div>', unsafe_allow_html=True)

# Load resources
with st.spinner("Loading AI model and drug database..."):
    try:
        df, faiss_index, embeddings = load_database()
        model = load_model()
        db_loaded = True
    except Exception as e:
        st.error(f"Failed to load system: {e}")
        db_loaded = False

if db_loaded:
    # Stats row
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-chip">📊 {len(df)} NAFDAC Drugs Loaded</div>
        <div class="stat-chip">🤖 all-MiniLM-L6-v2 Model</div>
        <div class="stat-chip">⚡ FAISS Vector Index</div>
        <div class="stat-chip">🇳🇬 Nigeria Drug Registry</div>
    </div>
    """, unsafe_allow_html=True)

    # ─── TABS ─────────────────────────────────────────────────────────────────
    tab_search, tab_image, tab_history, tab_about = st.tabs(
        ["🔍 Text Search", "📸 Image / OCR", "🕐 History", "ℹ️ About"]
    )

    # ─────────────────────────────── TEXT SEARCH TAB ──────────────────────────
    with tab_search:
        st.markdown('<div class="section-label">Query the drug database</div>', unsafe_allow_html=True)

        query_input = st.text_input(
            "Search drugs by symptom, condition, or drug name:",
            placeholder='e.g. "fever and pain", "malaria", "high blood pressure"...',
            key="query_field"
        )

        col_search, col_thresh = st.columns([3, 1])
        with col_thresh:
            threshold = st.slider("Min similarity", 0.1, 0.9, 0.35, 0.05, help="Lower = more results, higher = stricter matching")
        with col_search:
            search_btn = st.button("🔍 Search Database", use_container_width=True, key="search_btn")

        if search_btn and query_input:
            t0 = time.time()
            with st.spinner("Searching NAFDAC drug database..."):
                results = semantic_search(query_input, df, faiss_index, model, top_k=6, threshold=threshold)
            elapsed = time.time() - t0

            st.session_state.last_results = results
            st.session_state.last_query = query_input
            st.session_state.search_history.insert(0, {
                "query": query_input,
                "count": len(results),
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
                "mode": "text"
            })

            if results:
                st.markdown(f'<div class="section-label">{len(results)} result(s) — {elapsed:.2f}s</div>', unsafe_allow_html=True)
                for drug in results:
                    render_drug_card(drug)
            else:
                st.markdown("""
                <div class="no-results">
                    🔍 No drugs matched your query above the similarity threshold.<br>
                    Try different keywords or lower the similarity slider.
                </div>
                """, unsafe_allow_html=True)

    # ─────────────────────────────── IMAGE / OCR TAB ──────────────────────────
    with tab_image:
        st.markdown('<div class="section-label">Upload a prescription or drug label image</div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
            help="Supports JPG, PNG, BMP, TIFF, WEBP"
        )

        if uploaded_file:
            col_img, col_ocr = st.columns([1, 1])
            with col_img:
                st.markdown('<div class="section-label">Uploaded image</div>', unsafe_allow_html=True)
                image = Image.open(uploaded_file)
                st.image(image, use_column_width=True)

            with col_ocr:
                st.markdown('<div class="section-label">OCR Pipeline</div>', unsafe_allow_html=True)
                if st.button("🔬 Run OCR + Search", use_container_width=True, key="ocr_btn"):
                    with st.spinner("Running Tesseract OCR..."):
                        t0 = time.time()
                        ocr_text = extract_text_from_image(image)
                        ocr_time = time.time() - t0
                        st.session_state.ocr_text = ocr_text

                    st.markdown(f'<div class="section-label">OCR extracted text ({ocr_time:.2f}s)</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="ocr-box">{ocr_text[:500] if ocr_text else "No text detected"}</div>', unsafe_allow_html=True)

                    if ocr_text and not ocr_text.startswith("OCR error"):
                        with st.spinner("Running semantic search on extracted text..."):
                            results = semantic_search(ocr_text, df, faiss_index, model, top_k=5, threshold=0.3)

                        st.session_state.last_results = results
                        st.session_state.last_query = f"[OCR] {ocr_text[:60]}..."
                        st.session_state.search_history.insert(0, {
                            "query": f"[IMG] {uploaded_file.name}",
                            "count": len(results),
                            "time": datetime.datetime.now().strftime("%H:%M:%S"),
                            "mode": "image"
                        })

                        if results:
                            st.markdown("---")
                            st.markdown(f'<div class="section-label">{len(results)} drug(s) matched from OCR text</div>', unsafe_allow_html=True)
                            for drug in results:
                                render_drug_card(drug)

                    elif ocr_text.startswith("OCR error"):
                        st.error(ocr_text)

    # ─────────────────────────────── HISTORY TAB ──────────────────────────────
    with tab_history:
        st.markdown('<div class="section-label">Recent searches</div>', unsafe_allow_html=True)
        if not st.session_state.search_history:
            st.markdown('<div class="no-results">No search history yet. Run some searches first.</div>', unsafe_allow_html=True)
        else:
            for entry in st.session_state.search_history[:20]:
                mode_icon = "📸" if entry["mode"] == "image" else "🔍"
                st.markdown(f"""
                <div class="drug-card" style="padding:0.8rem 1.2rem; display:flex; justify-content:space-between; align-items:center;">
                    <span style="color:#b8d0e8;">{mode_icon} {entry['query']}</span>
                    <span>
                        <span class="nafdac-badge">{entry['count']} result(s)</span>
                        <span style="color:#3a6080; font-size:0.72rem; font-family:monospace; margin-left:12px;">{entry['time']}</span>
                    </span>
                </div>
                """, unsafe_allow_html=True)
            if st.button("🗑️ Clear History"):
                st.session_state.search_history = []
                st.rerun()

    # ─────────────────────────────── ABOUT TAB ────────────────────────────────
    with tab_about:
        st.markdown('<div class="section-label">System Information</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class="drug-card">
                <div class="drug-name">🔍 Semantic Search</div>
                <div class="drug-field-value" style="margin-top:8px;">
                    Powered by <strong>Sentence Transformers all-MiniLM-L6-v2</strong> and
                    <strong>FAISS</strong> vector similarity search. Understands meaning —
                    not just keyword matching. Similarity threshold configurable.
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="drug-card">
                <div class="drug-name">📸 Multimodal OCR</div>
                <div class="drug-field-value" style="margin-top:8px;">
                    Upload prescription images or drug labels.
                    <strong>OpenCV</strong> preprocessing + <strong>Tesseract OCR</strong>
                    extracts text, which is then semantically searched in the database.
                </div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="drug-card">
                <div class="drug-name">🇳🇬 NAFDAC Database</div>
                <div class="drug-field-value" style="margin-top:8px;">
                    Contains only drugs registered with Nigeria's
                    <strong>National Agency for Food & Drug Administration and Control</strong>.
                    Each entry includes NAFDAC number, dosage, side effects, contraindications,
                    and storage guidelines.
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="drug-card">
                <div class="drug-name">⚡ Performance</div>
                <div class="drug-field-value" style="margin-top:8px;">
                    Text query target: <strong>≤3 seconds</strong><br>
                    Image query target: <strong>≤6 seconds</strong><br>
                    FAISS index: <strong>loaded at startup</strong><br>
                    Database target: <strong>300–500 drugs</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="drug-card">
            <div class="drug-name">🛠 Tech Stack</div>
            <div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:10px;">
                <span class="nafdac-badge">Python 3.9+</span>
                <span class="nafdac-badge">Streamlit</span>
                <span class="nafdac-badge">Sentence Transformers</span>
                <span class="nafdac-badge">FAISS</span>
                <span class="nafdac-badge">Tesseract OCR</span>
                <span class="nafdac-badge">OpenCV</span>
                <span class="nafdac-badge">Pillow</span>
                <span class="nafdac-badge">Pandas</span>
                <span class="nafdac-badge">NumPy</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─── FOOTER ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding:1.5rem 0 0.5rem; color:#1e3a52;
font-family:'IBM Plex Mono',monospace; font-size:0.65rem; letter-spacing:1.5px;">
MEDINFONAIJA · NAFDAC-APPROVED DATABASE · FOR EDUCATIONAL USE ONLY · NOT A SUBSTITUTE FOR MEDICAL ADVICE
</div>
""", unsafe_allow_html=True)