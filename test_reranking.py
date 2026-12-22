
from backend.retrieval.hybrid_search import hybrid_search
from backend.reranking.reranker import rerank_documents

query = "What  are the data types in python ?"
user_id = "2"  # Use the actual document owner's ID

print("\n========== HYBRID SEARCH ==========")

hybrid_results = hybrid_search(
    query=query,
    user_id=user_id,
    k=10,
    fetch_k=20
)

print("Hybrid results:", len(hybrid_results))

for i, (doc, score) in enumerate(hybrid_results, 1):
    print(f"\nDocument {i} | Retrieval score: {score}")
    print(doc.page_content[:300])

print("\n========== RERANKING ==========")

reranked_results = rerank_documents(
    question=query,
    documents=hybrid_results,
    top_k=5
)

print("Reranked results:", len(reranked_results))

for i, (doc, score) in enumerate(reranked_results, 1):
    print(f"\nDocument {i} | Rerank score: {score}")
    print(doc.page_content[:300])
