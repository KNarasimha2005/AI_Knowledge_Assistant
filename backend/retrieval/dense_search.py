from backend.embeddings.embedding_model import get_embedding_model
from backend.document_management.document_registry import get_shared_documents
from langchain_chroma import Chroma
from functools import lru_cache
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHROMA_DB_DIR = Path(os.getenv("CHROMA_DB_DIR") or PROJECT_ROOT / "chroma_db")


@lru_cache(maxsize=1)
def get_vectorstore():

    embeddings = get_embedding_model()

    vectorstore = Chroma(
        collection_name="knowledge_base",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DB_DIR),
    )

    return vectorstore


def dense_search(query, user_id, k=5):

    vectorstore = get_vectorstore()

    user_id = str(user_id)

    # Documents owned by the current user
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

    results = vectorstore.similarity_search(query, k=k, filter=search_filter)

    return results
