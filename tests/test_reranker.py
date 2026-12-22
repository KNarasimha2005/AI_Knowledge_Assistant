from unittest.mock import patch

from langchain_core.documents import Document

from backend.reranking.reranker import rerank_documents


def create_document(content, source="test.pdf", page="0"):
    return Document(page_content=content, metadata={"source": source, "page": page})


@patch("backend.reranking.reranker.get_reranker")
def test_reranker_sorts_by_score(mock_get_reranker):
    doc1 = create_document("First document", page="0")
    doc2 = create_document("Second document", page="1")

    mock_get_reranker.return_value.predict.return_value = [0.5, 2.5]

    results = rerank_documents("test question", [(doc1, 0.1), (doc2, 0.2)])

    assert results[0][0] == doc2
    assert results[1][0] == doc1
    assert results[0][1] == 2.5


@patch("backend.reranking.reranker.get_reranker")
def test_reranker_filters_low_scores(mock_get_reranker):
    doc1 = create_document("Relevant document", page="0")
    doc2 = create_document("Irrelevant document", page="1")

    mock_get_reranker.return_value.predict.return_value = [2.0, -15.0]

    results = rerank_documents("test question", [(doc1, 0.1), (doc2, 0.2)])

    assert len(results) == 1
    assert results[0][0] == doc1


@patch("backend.reranking.reranker.get_reranker")
def test_reranker_removes_duplicate_pages(mock_get_reranker):
    doc1 = create_document("First chunk", page="0")
    doc2 = create_document("Second chunk", page="0")
    doc3 = create_document("Third chunk", page="1")

    mock_get_reranker.return_value.predict.return_value = [1.0, 3.0, 2.0]

    results = rerank_documents("test question", [(doc1, 0.1), (doc2, 0.2), (doc3, 0.3)])

    assert len(results) == 2
    assert results[0][0] == doc2
    assert results[1][0] == doc3


@patch("backend.reranking.reranker.get_reranker")
def test_reranker_respects_top_k(mock_get_reranker):
    documents = [(create_document(f"Document {i}", page=str(i)), 0.1) for i in range(5)]

    mock_get_reranker.return_value.predict.return_value = [5.0, 4.0, 3.0, 2.0, 1.0]

    results = rerank_documents("test question", documents, top_k=2)

    assert len(results) == 2


def test_reranker_returns_empty_for_no_documents():
    results = rerank_documents("test question", [])

    assert results == []
