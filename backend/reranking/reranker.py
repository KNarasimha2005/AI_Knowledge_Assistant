from functools import lru_cache
from sentence_transformers import CrossEncoder
import logging

logger = logging.getLogger(__name__)
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Minimum Cross-Encoder relevance score.
MIN_RELEVANCE_SCORE = -6.0


@lru_cache(maxsize=1)
def get_reranker():
    """Load the Cross-Encoder model only once."""
    return CrossEncoder(MODEL_NAME)


def rerank_documents(question, documents, top_k=5, min_score=MIN_RELEVANCE_SCORE):
    """
    Rerank retrieved documents using Cross-Encoder.

    Input:
        [(document, retrieval_score), ...]

    Output:
        [(document, rerank_score), ...]
    """

    if not documents:
        return []

    reranker = get_reranker()

    pairs = [[question, doc.page_content] for doc, _ in documents]

    scores = reranker.predict(pairs)
    logger.debug("Cross-Encoder reranking completed for %d documents.", len(scores))

    reranked_results = [
        (doc, float(score)) for (doc, _), score in zip(documents, scores)
    ]

    reranked_results.sort(key=lambda item: item[1], reverse=True)

    # Remove chunks below the minimum relevance threshold.
    filtered_results = [
        (doc, score) for doc, score in reranked_results if score >= min_score
    ]

    # Remove duplicate pages, keeping the highest-scoring chunk.
    unique_results = []
    seen_pages = set()

    for doc, score in filtered_results:
        page_id = (
            doc.metadata.get("source", ""),
            str(doc.metadata.get("page", "")),
        )

        if page_id not in seen_pages:
            seen_pages.add(page_id)
            unique_results.append((doc, score))

    return unique_results[:top_k]
