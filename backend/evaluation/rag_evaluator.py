# ==========================================
# RAG RETRIEVAL EVALUATION
# ==========================================


import os


def get_document_id(document):
    """
    Identify a document using its filename and page.
    """

    source = document.metadata.get("source", "")
    page = document.metadata.get("page", "")

    filename = os.path.basename(source)

    return (
        filename,
        str(page),
    )


def get_unique_retrieved_ids(retrieved_documents, k=None):
    """
    Return unique filename/page IDs while preserving retrieval order.
    """
    if k is not None:
        retrieved_documents = retrieved_documents[:k]

    unique_ids = []

    for document, _ in retrieved_documents:
        doc_id = get_document_id(document)

        if doc_id not in unique_ids:
            unique_ids.append(doc_id)

    return unique_ids


def precision_at_k(retrieved_documents, relevant_ids, k=5):
    if k <= 0:
        return 0.0

    retrieved_ids = get_unique_retrieved_ids(
        retrieved_documents,
        k,
    )

    if not retrieved_ids:
        return 0.0

    relevant_count = sum(1 for doc_id in retrieved_ids if doc_id in relevant_ids)

    return relevant_count / len(retrieved_ids)


def recall_at_k(retrieved_documents, relevant_ids, k=5):
    if not relevant_ids or k <= 0:
        return 0.0

    retrieved_ids = get_unique_retrieved_ids(
        retrieved_documents,
        k,
    )

    relevant_count = sum(1 for doc_id in retrieved_ids if doc_id in relevant_ids)

    return relevant_count / len(relevant_ids)


def hit_rate_at_k(retrieved_documents, relevant_ids, k=5):
    retrieved_ids = get_unique_retrieved_ids(
        retrieved_documents,
        k,
    )

    return float(any(doc_id in relevant_ids for doc_id in retrieved_ids))


def mean_reciprocal_rank(retrieved_documents, relevant_ids):
    retrieved_ids = get_unique_retrieved_ids(retrieved_documents)

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def evaluate_retrieval(retrieved_documents, relevant_ids, k=5):
    return {
        "precision_at_k": precision_at_k(retrieved_documents, relevant_ids, k),
        "recall_at_k": recall_at_k(retrieved_documents, relevant_ids, k),
        "hit_rate_at_k": hit_rate_at_k(retrieved_documents, relevant_ids, k),
        "mrr": mean_reciprocal_rank(retrieved_documents, relevant_ids),
    }
