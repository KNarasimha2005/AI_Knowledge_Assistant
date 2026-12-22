from pathlib import Path
from langchain_chroma import Chroma

from backend.loaders.pdf_loader import load_pdf
from backend.processing.chunking import split_documents
from backend.embeddings.embedding_model import get_embedding_model

# 1. Locate an existing PDF
print("\nLoading PDF...")

pdf_path = Path(
    "documents/59316912f43e4a939f52b08dd35efa7c_v4_restored_python_notes.pdf"
)

if not pdf_path.exists():
    raise FileNotFoundError(f"PDF not found: {pdf_path}")

documents = load_pdf(str(pdf_path))

print("Total pages:", len(documents))


# 2. Split documents
print("\nSplitting documents...")

chunks = split_documents(documents)

print("Total chunks:", len(chunks))


# 3. Load embedding model
print("\nLoading embedding model...")

embeddings = get_embedding_model()

print("Embedding model loaded!")


# 4. Create temporary ChromaDB collection
print("\nCreating temporary test collection...")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="rag_test_collection",
    persist_directory="./chroma_test_db",
)

print("Test documents stored successfully!")


# 5. Test retrieval
print("\nTesting similarity search...")

query = "What is Python used for?"

results = vectorstore.similarity_search(query, k=3)

for i, result in enumerate(results):

    print(f"\nResult {i+1}:")
    print(result.page_content)
    print("Metadata:", result.metadata)


print("\nRAG foundation test completed!")
