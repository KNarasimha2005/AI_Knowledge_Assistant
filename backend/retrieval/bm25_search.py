from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from backend.retrieval.dense_search import get_vectorstore
from backend.document_management.document_registry import get_shared_documents


def get_documents(user_id):

    vectorstore = get_vectorstore()

    user_id = str(user_id)

    # Current user's own documents
    allowed_filters = [{"user_id": user_id}]

    # Documents shared with the current user
    shared_documents = get_shared_documents(user_id)

    for document in shared_documents:

        owner_id = str(document["user_id"])
        filename = document["filename"]

        allowed_filters.append(
            {"$and": [{"user_id": owner_id}, {"document_id": filename}]}
        )

    # Build ChromaDB filter
    if len(allowed_filters) == 1:
        search_filter = allowed_filters[0]
    else:
        search_filter = {"$or": allowed_filters}

    data = vectorstore.get(where=search_filter, include=["documents", "metadatas"])

    documents = []

    for text, metadata in zip(data["documents"], data["metadatas"]):

        documents.append(Document(page_content=text, metadata=metadata or {}))

    return documents


def bm25_search(query, user_id, k=5):

    documents = get_documents(user_id)

    if not documents:
        return []

    tokenized_docs = [doc.page_content.lower().split() for doc in documents]

    bm25 = BM25Okapi(tokenized_docs)

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    results = [documents[i] for i in ranked_indices[:k] if scores[i] > 0]

    return results
