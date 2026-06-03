import time
import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import settings, logger
from backend.model import get_db
from backend.search import semantic_search
from backend.ocr import extract_text
from PIL import Image


import utils.transport
import utils.session
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    get_db()
    yield
    logger.info("Shutting down")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str
    top_k: int = settings.DEFAULT_TOP_K
    threshold: float = settings.DEFAULT_THRESHOLD


class SearchResponse(BaseModel):
    results: list[dict]
    elapsed: float
    query: str


class HealthResponse(BaseModel):
    status: str
    version: str
    drug_count: int
    model: str


@app.get("/health", response_model=HealthResponse)
def health():
    db = get_db()
    return HealthResponse(
        status="ok",
        version=settings.APP_VERSION,
        drug_count=db.drug_count,
        model=settings.MODEL_NAME,
    )


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest):
    db = get_db()
    t0 = time.time()
    results = semantic_search(req.query, db, top_k=req.top_k, threshold=req.threshold)
    elapsed = time.time() - t0
    return SearchResponse(results=results, elapsed=round(elapsed, 3), query=req.query)


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...), threshold: float = Form(settings.DEFAULT_THRESHOLD)):
    db = get_db()
    t0 = time.time()

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    ocr_text = extract_text(image)
    if not ocr_text:
        return {
            "ocr_text": "",
            "results": [],
            "elapsed": round(time.time() - t0, 3),
            "error": "No text could be extracted from the image",
        }

    results = semantic_search(ocr_text, db, threshold=threshold)
    elapsed = time.time() - t0
    return {
        "ocr_text": ocr_text,
        "results": results,
        "elapsed": round(elapsed, 3),
    }


@app.get("/drugs")
def list_drugs():
    db = get_db()
    return {"drugs": db.df.to_dict(orient="records")}
