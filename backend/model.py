import os
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

from backend.config import settings, logger


class DrugDatabase:
    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.index: faiss.Index | None = None
        self.model: SentenceTransformer | None = None
        self._loaded = False

    def load(self) -> None:
        logger.info("Loading drug database and model...")

        if not os.path.exists(settings.CSV_PATH):
            raise FileNotFoundError(f"CSV not found at {settings.CSV_PATH}")

        self.df = pd.read_csv(settings.CSV_PATH)
        logger.info(f"Loaded {len(self.df)} drugs from CSV")

        if "search_text" not in self.df.columns:
            self.df["search_text"] = (
                self.df["brand_name"].fillna("")
                + " "
                + self.df["generic_name"].fillna("")
                + " "
                + self.df["indications"].fillna("")
            )

        logger.info(f"Loading model: {settings.MODEL_NAME}")
        self.model = SentenceTransformer(settings.MODEL_NAME)

        texts = self.df["search_text"].tolist()
        logger.info("Encoding drug texts...")
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype="float32")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self._loaded = True
        logger.info(f"FAISS index built with {self.index.ntotal} vectors (dim={dim})")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def drug_count(self) -> int:
        return len(self.df) if self.df is not None else 0


_db = DrugDatabase()


def get_db() -> DrugDatabase:
    if not _db.is_loaded:
        _db.load()
    return _db
