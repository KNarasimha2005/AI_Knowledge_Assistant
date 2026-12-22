from backend.retrieval.dense_search import dense_search
from backend.retrieval.bm25_search import bm25_search, get_documents

user_id = "4"
query = "Python programming topics"

print("\n========== BM25 DOCUMENT CHECK ==========")

documents = get_documents(user_id)
print("BM25 available chunks:", len(documents))

print("\n========== DENSE SEARCH TEST ==========")

dense_results = dense_search(query, user_id, k=10)
print("Dense results:", len(dense_results))

print("\n========== BM25 SEARCH TEST ==========")

bm25_results = bm25_search(query, user_id, k=10)
print("BM25 results:", len(bm25_results))

print("\n========== RESULT OWNERS ==========")

for doc in dense_results:
    print("Dense:", doc.metadata.get("user_id"), doc.metadata.get("document_id"))

for doc in bm25_results:
    print("BM25:", doc.metadata.get("user_id"), doc.metadata.get("document_id"))
