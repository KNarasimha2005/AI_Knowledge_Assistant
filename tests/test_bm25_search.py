from unittest.mock import patch

from langchain_core.documents import Document

from backend.retrieval.bm25_search import get_documents, bm25_search


@patch("backend.retrieval.bm25_search.get_shared_documents")
@patch("backend.retrieval.bm25_search.get_vectorstore")
def test_get_documents_applies_user_filter(mock_vectorstore, mock_shared):

    mock_shared.return_value = []

    mock_vectorstore.return_value.get.return_value = {
        "documents": ["Python programming notes"],
        "metadatas": [{"user_id": "2", "source": "python.pdf"}],
    }

    results = get_documents(user_id="2")

    assert len(results) == 1
    assert isinstance(results[0], Document)
    assert results[0].page_content == "Python programming notes"

    mock_vectorstore.return_value.get.assert_called_once_with(
        where={"user_id": "2"}, include=["documents", "metadatas"]
    )


@patch("backend.retrieval.bm25_search.get_shared_documents")
@patch("backend.retrieval.bm25_search.get_vectorstore")
def test_get_documents_includes_shared_documents(mock_vectorstore, mock_shared):

    mock_shared.return_value = [{"user_id": "1", "filename": "shared.pdf"}]

    mock_vectorstore.return_value.get.return_value = {"documents": [], "metadatas": []}

    get_documents(user_id="2")

    expected_filter = {
        "$or": [
            {"user_id": "2"},
            {"$and": [{"user_id": "1"}, {"document_id": "shared.pdf"}]},
        ]
    }

    mock_vectorstore.return_value.get.assert_called_once_with(
        where=expected_filter, include=["documents", "metadatas"]
    )


@patch("backend.retrieval.bm25_search.get_documents")
def test_bm25_search_ranks_relevant_documents(mock_get_documents):

    doc1 = Document(page_content="Python programming language software development")
    doc2 = Document(page_content="Cooking food recipes kitchen ingredients")
    doc3 = Document(page_content="Python programming tutorial coding software")

    mock_get_documents.return_value = [doc1, doc2, doc3]

    results = bm25_search("Python programming", user_id="2")

    assert len(results) >= 1
    assert results[0] in [doc1, doc3]


@patch("backend.retrieval.bm25_search.get_documents")
def test_bm25_search_respects_top_k(mock_get_documents):

    documents = [
        Document(page_content="Python programming tutorial coding"),
        Document(page_content="Python programming software development"),
        Document(page_content="Cooking food recipes kitchen"),
        Document(page_content="Gardening plants flowers soil"),
        Document(page_content="Travel hotels tourism vacation"),
    ]

    mock_get_documents.return_value = documents

    results = bm25_search("Python programming", user_id="2", k=2)

    assert len(results) == 2


@patch("backend.retrieval.bm25_search.get_documents")
def test_bm25_search_returns_empty_when_no_documents(mock_get_documents):

    mock_get_documents.return_value = []

    results = bm25_search("Python", user_id="2")

    assert results == []


@patch("backend.retrieval.bm25_search.get_documents")
def test_bm25_search_returns_empty_when_no_match(mock_get_documents):

    mock_get_documents.return_value = [
        Document(page_content="Cooking recipes"),
        Document(page_content="Gardening tips"),
    ]

    results = bm25_search("Python programming", user_id="2")

    assert results == []
