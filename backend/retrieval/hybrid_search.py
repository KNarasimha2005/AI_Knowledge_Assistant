from backend.retrieval.dense_search import dense_search
from backend.retrieval.bm25_search import bm25_search


def hybrid_search(query, user_id, k=5, fetch_k=10, dense_weight=1.0, bm25_weight=1.0):

    if dense_weight < 0 or bm25_weight < 0:
        raise ValueError("Retrieval weights cannot be negative.")

    if dense_weight == 0 and bm25_weight == 0:
        raise ValueError("At least one retrieval weight must be greater than zero.")

    dense_results = dense_search(query, user_id=user_id, k=fetch_k)

    bm25_results = bm25_search(query, user_id=user_id, k=fetch_k)

    rrf_scores = {}
    documents = {}

    rrf_k = 60

    # Process dense results
    for rank, doc in enumerate(dense_results, start=1):

        doc_id = (
            doc.metadata.get("source", ""),
            doc.metadata.get("page", ""),
            doc.page_content,
        )

        documents[doc_id] = doc

        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + dense_weight / (rrf_k + rank)

    # Process BM25 results
    for rank, doc in enumerate(bm25_results, start=1):

        doc_id = (
            doc.metadata.get("source", ""),
            doc.metadata.get("page", ""),
            doc.page_content,
        )

        documents[doc_id] = doc

        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + bm25_weight / (rrf_k + rank)

    ranked_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

    results = [(documents[doc_id], rrf_scores[doc_id]) for doc_id in ranked_ids[:k]]

    return results
