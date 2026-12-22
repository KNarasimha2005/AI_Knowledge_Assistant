
from langchain_chroma import Chroma

def create_vectorstore(chunks, embeddings):

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="knowledge_base",
        persist_directory="./chroma_db"
    )

    return vectorstore
