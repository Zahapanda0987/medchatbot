import numpy as np
import time

from backend.config import settings, logger


def semantic_search(
    query: str,
    db,
    top_k: int = None,
    threshold: float = None,
) -> list[dict]:
    if top_k is None:
        top_k = settings.DEFAULT_TOP_K
    if threshold is None:
        threshold = settings.DEFAULT_THRESHOLD

    query = query.strip()
    if not query:
        return []

    logger.info(f'Search query: "{query[:80]}" | top_k={top_k} threshold={threshold}')

    t0 = time.time()
    q_vec = db.model.encode([query], normalize_embeddings=True)
    q_vec = np.array(q_vec, dtype="float32")

    scores, indices = db.index.search(q_vec, top_k)
    elapsed = time.time() - t0

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if score >= threshold:
            row = db.df.iloc[idx].to_dict()
            row["confidence"] = float(score)
            results.append(row)

    logger.info(f"Search returned {len(results)} results in {elapsed:.3f}s")
    return results
