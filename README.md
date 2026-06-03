# MedInfoNaija 💊

NAFDAC-approved medication information system with semantic search and OCR.

## Project Structure

```
medchatbot/
├── backend/              # FastAPI backend + ML
│   ├── main.py           # API server (start here)
│   ├── config.py         # Settings + logging
│   ├── model.py          # SentenceTransformer + FAISS index
│   ├── search.py         # Semantic search logic
│   └── ocr.py            # Tesseract OCR pipeline
├── frontend/             # Streamlit UI
│   └── app.py            # Frontend (start here)
├── data/
│   └── mock_drugs.csv    # Drug database
├── logs/                 # Auto-created log files
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt

# Ensure Tesseract is installed (for OCR)
# Linux:  sudo apt install tesseract-ocr
# Mac:    brew install tesseract
# Windows: https://github.com/UB-Mannheim/tesseract/wiki
```

## Running

### 1. Start the Backend (API + ML)

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

The backend loads the SentenceTransformer model, builds a FAISS index from `mock_drugs.csv`, and serves the search/OCR API on port 8000.

### 2. Start the Frontend (Streamlit)

```bash
streamlit run frontend/app.py
```

The frontend connects to the backend at `http://localhost:8000` and provides a chat-like UI.

Open your browser at **http://localhost:8501**.

## Configuration

| Env Variable | Default | Description |
|---|---|---|
| `HOST` | `0.0.0.0` | Backend bind address |
| `PORT` | `8000` | Backend port |
| `DEBUG` | `false` | Enable debug mode |
| `LOG_LEVEL` | `INFO` | Log level: DEBUG, INFO, WARNING, ERROR |
| `MODEL_NAME` | `all-MiniLM-L6-v2` | SentenceTransformer model |
| `DEFAULT_TOP_K` | `5` | Default search result count |
| `DEFAULT_THRESHOLD` | `0.35` | Default similarity threshold |
| `API_BASE` | `http://localhost:8000` | Frontend → backend URL |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | System health + stats |
| POST | `/search` | `{"query": "...", "top_k": 5, "threshold": 0.35}` |
| POST | `/ocr` | Multipart image upload → OCR + search |
| GET | `/drugs` | List all drugs |

## Logging

Logs are written to `logs/medchatbot.log` (rotating, 5×10MB) and stderr. Set `LOG_LEVEL=DEBUG` for verbose output.

## Example Queries

- "fever medicine"
- "malaria treatment"
- "antibiotic for cough"
- "side effects of amoxicillin"
- "what is amlodipine used for"

## Tech Stack

- **Backend:** FastAPI, SentenceTransformers, FAISS, Tesseract OCR, OpenCV
- **Frontend:** Streamlit
- **Data:** Pandas, CSV
