from backend.retrieval.dense_search import dense_search
from backend.retrieval.bm25_search import bm25_search
from backend.retrieval.hybrid_search import hybrid_search

query = "What is Python used for?"
user_id = "2"

# 1. Dense Search
print("\n========== DENSE SEARCH ==========")

dense_results = dense_search(query, user_id=user_id, k=3)

for i, doc in enumerate(dense_results):
    print(f"\nResult {i+1}:")
    print(doc.page_content)


# 2. BM25 Search
print("\n========== BM25 SEARCH ==========")

bm25_results = bm25_search(query, user_id=user_id, k=3)

for i, doc in enumerate(bm25_results):
    print(f"\nResult {i+1}:")
    print(doc.page_content)


# 3. Hybrid Search
print("\n========== HYBRID SEARCH ==========")

hybrid_results = hybrid_search(query, user_id=user_id, k=5, fetch_k=10)

for i, (doc, score) in enumerate(hybrid_results):
    print(f"\nResult {i+1}:")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)
    print("RRF Score:", score)
