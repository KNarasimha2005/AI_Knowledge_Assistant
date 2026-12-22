from unittest.mock import patch

from backend.embeddings.embedding_model import get_embedding_model


@patch("backend.embeddings.embedding_model.HuggingFaceEmbeddings")
def test_embedding_model_loads_once(mock_embeddings):

    get_embedding_model.cache_clear()

    try:
        first_model = get_embedding_model()
        second_model = get_embedding_model()

        # Both calls should return the same cached object.
        assert first_model is second_model

        # The actual embedding model should be initialized only once.
        mock_embeddings.assert_called_once_with(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    finally:
        get_embedding_model.cache_clear()


def test_embedding_model_cache_is_enabled():

    assert get_embedding_model.cache_info().maxsize == 1
