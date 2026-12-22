import pytest
from unittest.mock import patch
from langchain_core.documents import Document

from backend.retrieval.hybrid_search import hybrid_search


def create_document(content, source="test.pdf", page="0"):
    return Document(page_content=content, metadata={"source": source, "page": page})


@patch("backend.retrieval.hybrid_search.bm25_search")
@patch("backend.retrieval.hybrid_search.dense_search")
def test_hybrid_search_default_weights(mock_dense, mock_bm25):

    dense_doc = create_document("Python programming")
    bm25_doc = create_document("Machine learning")

    mock_dense.return_value = [dense_doc]
    mock_bm25.return_value = [bm25_doc]

    results = hybrid_search(query="Python", user_id="2")

    assert len(results) == 2
    assert all(isinstance(doc, Document) for doc, score in results)
    assert all(isinstance(score, float) for doc, score in results)


@patch("backend.retrieval.hybrid_search.bm25_search")
@patch("backend.retrieval.hybrid_search.dense_search")
def test_hybrid_search_custom_weights(mock_dense, mock_bm25):

    dense_doc = create_document("Python programming")
    bm25_doc = create_document("Machine learning")

    mock_dense.return_value = [dense_doc]
    mock_bm25.return_value = [bm25_doc]

    results = hybrid_search(
        query="Python", user_id="2", dense_weight=2.0, bm25_weight=1.0
    )

    assert results[0][0] == dense_doc
    assert results[0][1] > results[1][1]


def test_hybrid_search_rejects_negative_weights():

    with pytest.raises(ValueError):
        hybrid_search(query="Python", user_id="2", dense_weight=-1.0, bm25_weight=1.0)


def test_hybrid_search_rejects_both_zero_weights():

    with pytest.raises(ValueError):
        hybrid_search(query="Python", user_id="2", dense_weight=0, bm25_weight=0)


@patch("backend.retrieval.hybrid_search.bm25_search")
@patch("backend.retrieval.hybrid_search.dense_search")
def test_hybrid_search_removes_duplicate_documents(mock_dense, mock_bm25):

    shared_doc = create_document("Python programming")

    mock_dense.return_value = [shared_doc]
    mock_bm25.return_value = [shared_doc]

    results = hybrid_search(query="Python", user_id="2")

    assert len(results) == 1
    assert results[0][0].page_content == "Python programming"


@patch("backend.retrieval.hybrid_search.bm25_search")
@patch("backend.retrieval.hybrid_search.dense_search")
def test_hybrid_search_passes_user_id(mock_dense, mock_bm25):

    mock_dense.return_value = []
    mock_bm25.return_value = []

    hybrid_search(query="Python", user_id="2")

    mock_dense.assert_called_once_with("Python", user_id="2", k=10)

    mock_bm25.assert_called_once_with("Python", user_id="2", k=10)


@patch("backend.retrieval.hybrid_search.bm25_search")
@patch("backend.retrieval.hybrid_search.dense_search")
def test_hybrid_search_with_dense_disabled(mock_dense, mock_bm25):

    dense_doc = create_document("Dense result")
    bm25_doc = create_document("BM25 result")

    mock_dense.return_value = [dense_doc]
    mock_bm25.return_value = [bm25_doc]

    results = hybrid_search(query="Python", user_id="2", dense_weight=0, bm25_weight=1)

    assert len(results) == 2
    assert results[0][0] == bm25_doc
    assert results[0][1] > results[1][1]


@patch("backend.retrieval.hybrid_search.bm25_search")
@patch("backend.retrieval.hybrid_search.dense_search")
def test_hybrid_search_with_bm25_disabled(mock_dense, mock_bm25):

    dense_doc = create_document("Dense result")
    bm25_doc = create_document("BM25 result")

    mock_dense.return_value = [dense_doc]
    mock_bm25.return_value = [bm25_doc]

    results = hybrid_search(query="Python", user_id="2", dense_weight=1, bm25_weight=0)

    assert len(results) == 2
    assert results[0][0] == dense_doc
    assert results[0][1] > results[1][1]
