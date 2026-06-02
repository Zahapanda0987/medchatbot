# -------------------- SUPPRESS ALL WARNINGS AND LOGS --------------------
import warnings
warnings.filterwarnings('ignore')

import os
import sys
import logging

# Suppress TensorFlow, Transformers, and other debug logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Disable all logging
logging.disable(logging.CRITICAL)

# Suppress stderr and stdout temporarily (for model loading only)
class SuppressOutput:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr

# -------------------- NORMAL IMPORTS --------------------
import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from PIL import Image
import pytesseract
import cv2
import time
import re
from datetime import datetime

# -------------------- TESSERACT PATH --------------------
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="MedInfoNaija",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- FIX INVISIBLE TEXT - FORCE DARK TEXT ON LIGHT BACKGROUND --------------------
st.markdown("""
<style>
    /* Force all text to be dark and visible */
    .stApp, .stApp * {
        color: #1e293b !important;
    }
    
    /* But keep links and buttons with proper colors */
    .stButton button, .stButton button * {
        color: white !important;
    }
    
    /* Chat message specific styling */
    .user-message, .user-message * {
        color: #1e3a5f !important;
    }
    
    .bot-message, .bot-message * {
        color: #1e293b !important;
    }
    
    /* Sidebar text */
    [data-testid="stSidebar"] * {
        color: #1e293b !important;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #1e3a5f !important;
    }
    
    /* Input text */
    .stTextInput input, .stTextInput input * {
        color: #1e293b !important;
        background-color: white !important;
    }
    
    /* Info box text */
    .stAlert, .stAlert * {
        color: #1e293b !important;
    }
    
    /* Main background */
    .stApp {
        background-color: #f8fafc !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- CUSTOM CSS (Modern, Academic, Accessible) --------------------
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #f8fafc;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #1e3a5f;
        font-family: 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
        padding: 1rem;
    }
    
    /* Chat message containers */
    .user-message {
        background-color: #dbeafe;
        padding: 0.75rem 1rem;
        border-radius: 1.2rem;
        border-bottom-right-radius: 0.2rem;
        margin-bottom: 0.8rem;
        max-width: 80%;
        margin-left: auto;
        text-align: left;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        color: #1e3a5f;
    }
    
    .bot-message {
        background-color: #f1f5f9;
        padding: 0.75rem 1rem;
        border-radius: 1.2rem;
        border-bottom-left-radius: 0.2rem;
        margin-bottom: 0.8rem;
        max-width: 80%;
        margin-right: auto;
        text-align: left;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        color: #1e293b;
    }
    
    /* Timestamps */
    .message-time {
        font-size: 0.7rem;
        color: #64748b;
        margin-top: 0.25rem;
        display: block;
    }
    
    /* Input area */
    .stTextInput > div > div > input {
        border-radius: 2rem;
        border: 1px solid #cbd5e1;
        padding: 0.5rem 1rem;
        background-color: white;
        color: #1e293b;
    }
    
    .stButton > button {
        background-color: #2c7da0;
        color: white;
        border-radius: 2rem;
        border: none;
        padding: 0.4rem 1rem;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    
    .stButton > button:hover {
        background-color: #1e5a7a;
        transform: translateY(-1px);
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    
    /* File uploader */
    .stFileUploader > div {
        background-color: #ffffff;
        border: 1px dashed #cbd5e1;
        border-radius: 1rem;
    }
    
    /* Sidebar info cards */
    .info-card {
        background-color: #f1f5f9;
        border-radius: 0.75rem;
        padding: 0.75rem;
        margin-bottom: 1rem;
        color: #1e293b;
    }
    
    .status-badge {
        background-color: #e6f7e6;
        color: #2e7d32;
        padding: 0.2rem 0.5rem;
        border-radius: 1rem;
        font-size: 0.75rem;
        display: inline-block;
    }
    
    /* Confidence score highlight */
    .confidence {
        font-weight: 600;
        color: #2c7da0;
    }
    
    /* Responsive */
    @media (max-width: 768px) {
        .user-message, .bot-message {
            max-width: 95%;
        }
    }
</style>
""", unsafe_allow_html=True)

# -------------------- LOAD MOCK DATABASE & BUILD INDEX (WITHOUT LOGS) --------------------
@st.cache_resource
def load_mock_index():
    with SuppressOutput():
        df = pd.read_csv('mock_drugs.csv')
        df['search_text'] = df['brand_name'] + " " + df['generic_name'] + " " + df['indications']
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(df['search_text'].tolist(), show_progress_bar=False)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings.astype('float32'))
        mapping = df[['drug_id', 'brand_name', 'generic_name', 'nafdac_number',
                      'indications', 'dosage', 'side_effects', 'contraindications', 'storage']].to_dict('records')
    return model, index, mapping

# -------------------- INITIALIZE SESSION STATE --------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "bot", "content": "Welcome to MedInfoNaija. Ask me about any medication or upload a photo of a prescription/drug label.", "time": datetime.now().strftime("%H:%M")}
    ]

# -------------------- HELPER FUNCTIONS --------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def search(query, model, index, mapping, k=3):
    query_vec = model.encode([clean_text(query)])
    distances, indices = index.search(query_vec.astype('float32'), k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            similarity = 1 / (1 + distances[0][i])
            results.append((mapping[idx], similarity))
    results = [r for r in results if r[1] >= 0.4]
    return results

def preprocess_image(img):
    img_cv = np.array(img)
    if len(img_cv.shape) == 3:
        gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_cv
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return thresh

def extract_text_from_image(img):
    try:
        processed = preprocess_image(img)
        text = pytesseract.image_to_string(processed, config='--psm 6')
        if not text.strip():
            return None
        return clean_text(text)
    except Exception as e:
        st.error(f"OCR error: {e}")
        return None

# -------------------- LOAD MODEL, INDEX, MAPPING (SILENTLY) --------------------
with st.spinner("Initializing MedInfoNaija ..."):
    with SuppressOutput():
        model, index, mapping = load_mock_index()

# -------------------- MAIN UI --------------------
st.markdown("<h1 style='text-align: center; margin-bottom: 0.2rem;'>💊 MedInfoNaija</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #475569; margin-bottom: 2rem;'>Your NAFDAC‑approved medication assistant</p>", unsafe_allow_html=True)

# Two columns: chat area (70%) and sidebar info (30%)
chat_col, sidebar_col = st.columns([7, 3])

with chat_col:
    # Chat history container
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="user-message">
                    <strong>You</strong><br>{msg['content']}
                    <span class="message-time">{msg['time']}</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="bot-message">
                    <strong>🤖 MedInfoNaija</strong><br>{msg['content']}
                    <span class="message-time">{msg['time']}</span>
                </div>
                """, unsafe_allow_html=True)
    
    # Input area
    with st.container():
        st.markdown("---")
        col_input1, col_input2, col_input3 = st.columns([6, 1, 1])
        with col_input1:
            user_input = st.text_input("Type your question...", key="input", label_visibility="collapsed")
        with col_input2:
            uploaded_file = st.file_uploader("📷", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        with col_input3:
            send_btn = st.button("Send", use_container_width=True)
        
        # Process text input
        if send_btn and user_input:
            st.session_state.messages.append({"role": "user", "content": user_input, "time": datetime.now().strftime("%H:%M")})
            with st.spinner("Searching ..."):
                time.sleep(0.3)
                results = search(user_input, model, index, mapping)
            if results:
                response = "**Based on your query, here are the closest matches:**\n\n"
                for drug, score in results:
                    response += f"**{drug['brand_name']}** ({drug['generic_name']})\n"
                    response += f"- **NAFDAC:** {drug['nafdac_number']}\n"
                    response += f"- **Indications:** {drug['indications']}\n"
                    response += f"- **Dosage:** {drug['dosage']}\n"
                    response += f"- **Side effects:** {drug['side_effects']}\n"
                    response += f"- <span class='confidence'>Confidence: {score:.1%}</span>\n\n"
                response += "*⚠️ Always consult a healthcare professional.*"
            else:
                response = "I couldn't find a close match. Please rephrase or check the NAFDAC Green Book directly."
            st.session_state.messages.append({"role": "bot", "content": response, "time": datetime.now().strftime("%H:%M")})
            st.rerun()
        
        # Process image upload
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Prescription", width=250)
            st.session_state.messages.append({"role": "user", "content": "[Image uploaded]", "time": datetime.now().strftime("%H:%M")})
            with st.spinner("Reading image ..."):
                extracted = extract_text_from_image(image)
            if extracted:
                with st.spinner("Searching ..."):
                    results = search(extracted, model, index, mapping)
                if results:
                    response = f"**I read the image as:** `{extracted}`\n\n"
                    response += "**Here are the closest matches:**\n\n"
                    for drug, score in results:
                        response += f"**{drug['brand_name']}** ({drug['generic_name']})\n"
                        response += f"- **NAFDAC:** {drug['nafdac_number']}\n"
                        response += f"- **Indications:** {drug['indications']}\n"
                        response += f"- **Dosage:** {drug['dosage']}\n"
                        response += f"- **Side effects:** {drug['side_effects']}\n"
                        response += f"- <span class='confidence'>Confidence: {score:.1%}</span>\n\n"
                    response += "*⚠️ Always consult a healthcare professional.*"
                else:
                    response = f"I read the image as: `{extracted}`\n\nI could not find a close match. Try a clearer image or check the NAFDAC Green Book."
            else:
                response = "Unable to read the image. Please ensure it's clear, well‑lit, and contains printed text."
            st.session_state.messages.append({"role": "bot", "content": response, "time": datetime.now().strftime("%H:%M")})
            st.rerun()

# -------------------- SIDEBAR (Info, Status, Examples) --------------------
with sidebar_col:
    st.markdown("### ℹ️ About")
    st.markdown("""
    <div class="info-card">
    <strong>MedInfoNaija</strong> provides instant access to NAFDAC‑approved medication information using AI.
    <ul style="margin-top: 0.5rem;">
        <li>📝 <strong>Text queries</strong> – ask in plain English</li>
        <li>📷 <strong>Image upload</strong> – we read prescriptions/drug labels</li>
        <li>🔍 <strong>Semantic search</strong> – understands meaning, not just keywords</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📊 System Status")
    st.markdown(f"""
    <div class="info-card">
        <span class="status-badge">✅ Active</span><br>
        Database: <strong>{len(mapping)} drugs</strong> (sample)<br>
        Model: all-MiniLM-L6-v2<br>
        OCR: Tesseract 5.x
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 💡 Example Queries")
    st.markdown("""
    <div class="info-card">
    • "fever medicine"<br>
    • "malaria treatment"<br>
    • "antibiotic for cough"<br>
    • "side effects of amoxicillin"<br>
    • "what is amlodipine used for"
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📚 Data Source")
    st.markdown("""
    <div class="info-card">
    Curated from the <strong>NAFDAC Green Book</strong> and standard pharmaceutical references.  
    All entries are NAFDAC‑approved.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### ❗ Disclaimer")
    st.markdown("""
    <div class="info-card">
    <em>This tool is for informational purposes only. It does not replace professional medical advice. Always verify with a qualified healthcare provider.</em>
    </div>
    """, unsafe_allow_html=True)