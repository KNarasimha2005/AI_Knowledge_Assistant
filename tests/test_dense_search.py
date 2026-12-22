from unittest.mock import patch

from backend.retrieval.dense_search import dense_search


@patch("backend.retrieval.dense_search.get_shared_documents")
@patch("backend.retrieval.dense_search.get_vectorstore")
def test_dense_search_uses_user_filter(mock_vectorstore, mock_shared):

    mock_shared.return_value = []

    mock_vectorstore.return_value.similarity_search.return_value = [
        "document1",
        "document2",
    ]

    results = dense_search("Python", user_id="2", k=5)

    assert len(results) == 2

    mock_vectorstore.return_value.similarity_search.assert_called_once_with(
        "Python", k=5, filter={"user_id": "2"}
    )


@patch("backend.retrieval.dense_search.get_shared_documents")
@patch("backend.retrieval.dense_search.get_vectorstore")
def test_dense_search_includes_shared_documents(mock_vectorstore, mock_shared):

    mock_shared.return_value = [{"user_id": "1", "filename": "python_notes.pdf"}]

    mock_vectorstore.return_value.similarity_search.return_value = []

    dense_search("Python", user_id="2", k=5)

    expected_filter = {
        "$or": [
            {"user_id": "2"},
            {"$and": [{"user_id": "1"}, {"document_id": "python_notes.pdf"}]},
        ]
    }

    mock_vectorstore.return_value.similarity_search.assert_called_once_with(
        "Python", k=5, filter=expected_filter
    )


@patch("backend.retrieval.dense_search.get_shared_documents")
@patch("backend.retrieval.dense_search.get_vectorstore")
def test_dense_search_converts_user_id_to_string(mock_vectorstore, mock_shared):

    mock_shared.return_value = []
    mock_vectorstore.return_value.similarity_search.return_value = []

    dense_search("Python", user_id=2)

    mock_vectorstore.return_value.similarity_search.assert_called_once_with(
        "Python", k=5, filter={"user_id": "2"}
    )


@patch("backend.retrieval.dense_search.get_shared_documents")
@patch("backend.retrieval.dense_search.get_vectorstore")
def test_dense_search_returns_vectorstore_results(mock_vectorstore, mock_shared):

    mock_shared.return_value = []

    expected_results = ["document1", "document2"]

    mock_vectorstore.return_value.similarity_search.return_value = expected_results

    results = dense_search("Python", user_id="2")

    assert results == expected_results
