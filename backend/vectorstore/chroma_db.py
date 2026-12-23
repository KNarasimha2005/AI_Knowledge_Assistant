import os
from pathlib import Path

from langchain_chroma import Chroma

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHROMA_DB_DIR = Path(os.getenv("CHROMA_DB_DIR") or PROJECT_ROOT / "chroma_db")


def create_vectorstore(chunks, embeddings):

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="knowledge_base",
        persist_directory=str(CHROMA_DB_DIR),
    )

    return vectorstore
