from unittest.mock import patch, MagicMock
import backend.rag.chain as rag_chain
import pytest

from langchain_core.documents import Document
from backend.rag.prompt import rag_prompt

from backend.rag.chain import (
    get_message_value,
    build_history_text,
    prepare_sources,
    ask_question,
    rewrite_question,
)


def test_get_message_value_from_dictionary():

    message = {"role": "user", "content": "Hello"}

    assert get_message_value(message, "role") == "user"
    assert get_message_value(message, "content") == "Hello"


def test_get_message_value_from_object():

    message = MagicMock()
    message.role = "assistant"
    message.content = "Hello"

    assert get_message_value(message, "role") == "assistant"


def test_build_history_text():

    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "system", "content": "Ignore this"},
    ]

    result = build_history_text(history)

    assert "User: Hello" in result
    assert "Assistant: Hi there" in result
    assert "Ignore this" not in result


def test_build_history_text_limits_messages():

    history = [{"role": "user", "content": f"Message {i}"} for i in range(15)]

    result = build_history_text(history)

    assert result.count("User:") == 10


def test_build_history_text_limits_content_length():

    history = [{"role": "user", "content": "A" * 2000}]

    result = build_history_text(history)

    assert len(result) == 1506


def test_build_history_text_ignores_empty_messages():

    history = [{"role": "user", "content": ""}, {"role": "assistant", "content": "   "}]

    assert build_history_text(history) == ""


def test_prepare_sources():

    doc = Document(
        page_content="Python is a programming language.",
        metadata={"source": "documents/python_notes.pdf", "page": 0},
    )

    context, sources = prepare_sources([(doc, 2.345678)])

    assert context == "Python is a programming language."

    assert sources == [{"file": "python_notes.pdf", "page": 1, "rerank_score": 2.34568}]


def test_prepare_sources_removes_duplicate_sources():

    doc = Document(
        page_content="Python notes", metadata={"source": "python_notes.pdf", "page": 0}
    )

    context, sources = prepare_sources([(doc, 2.0), (doc, 2.0)])

    assert len(sources) == 1
    assert len(context.split("\n\n")) == 2


def test_ask_question_requires_user_id():

    with pytest.raises(ValueError, match="user_id is required"):
        ask_question("What is Python?")


@patch("backend.rag.chain.retrieve_documents")
def test_ask_question_returns_fallback_when_no_documents(mock_retrieve):

    mock_retrieve.return_value = ([], "What is Python?")

    result = ask_question("What is Python?", user_id="2")

    assert result["answer"] == (
        "I could not find sufficiently relevant information "
        "in your uploaded documents."
    )

    assert result["sources"] == []


@patch("backend.rag.chain.get_llm")
def test_summarize_conversation(mock_get_llm):

    from backend.rag.chain import summarize_conversation

    mock_get_llm.return_value.invoke.return_value.content = (
        "The user discussed Python programming."
    )

    history = [
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
    ]

    result = summarize_conversation(history)

    assert result == "The user discussed Python programming."


@patch("backend.rag.chain.get_llm")
def test_summarize_conversation_handles_llm_error(mock_get_llm):

    from backend.rag.chain import summarize_conversation

    mock_get_llm.return_value.invoke.side_effect = Exception("LLM error")

    history = [{"role": "user", "content": "Explain Python"}]

    result = summarize_conversation(history, existing_summary="Previous summary")

    assert result == "Previous summary"


def test_summarize_conversation_empty_history():

    from backend.rag.chain import summarize_conversation

    result = summarize_conversation([], existing_summary="Previous summary")

    assert result == "Previous summary"


@patch("backend.rag.chain.get_llm")
def test_rewrite_question(mock_get_llm):

    from backend.rag.chain import rewrite_question

    mock_get_llm.return_value.invoke.return_value.content = (
        "Explain the types of Python operators."
    )

    history = [
        {"role": "user", "content": "What are Python operators?"},
        {"role": "assistant", "content": "Python has several operators."},
    ]

    result = rewrite_question(
        "Explain its types?", history, "User: What are Python operators?"
    )

    assert result == "Explain the types of Python operators."


@patch("backend.rag.chain.get_llm")
def test_rewrite_prompt_resolves_prompting_topic(mock_get_llm):

    mock_get_llm.return_value.invoke.return_value.content = (
        "Explain the different types of prompting."
    )

    chat_history = [
        {"role": "user", "content": "What is prompting?"},
        {
            "role": "assistant",
            "content": "Prompting is giving instructions to a language model.",
        },
    ]

    result = rewrite_question(
        question="Explain its types.",
        chat_history=chat_history,
        history_text=build_history_text(chat_history),
    )

    assert result == "Explain the different types of prompting."


def test_rewrite_question_without_previous_user_message():

    from backend.rag.chain import rewrite_question

    history = [{"role": "assistant", "content": "Hello"}]

    result = rewrite_question("What is Python?", history, "")

    assert result == "What is Python?"


@patch("backend.rag.chain.get_llm")
def test_rewrite_question_empty_llm_response(mock_get_llm):

    from backend.rag.chain import rewrite_question

    mock_get_llm.return_value.invoke.return_value.content = ""

    history = [{"role": "user", "content": "What is Python?"}]

    result = rewrite_question("Explain it?", history, "User: What is Python?")

    assert result == "Explain it?"


@patch("backend.rag.chain.summarize_conversation", return_value="")
@patch("backend.rag.chain.rewrite_question", return_value="Python programming")
@patch("backend.rag.chain.rerank_documents")
@patch("backend.rag.chain.hybrid_search")
def test_retrieve_documents_calls_hybrid_and_reranker(
    mock_hybrid, mock_reranker, mock_rewrite, mock_summary
):

    from backend.rag.chain import retrieve_documents

    doc = Document(
        page_content="Python is a programming language.",
        metadata={"source": "python.pdf", "page": 0},
    )

    mock_hybrid.return_value = [(doc, 0.5)]
    mock_reranker.return_value = [(doc, 2.0)]

    results, query = retrieve_documents("What is Python?", [], "", user_id="2")

    assert results == [(doc, 2.0)]
    assert query == "Python programming"

    mock_hybrid.assert_called_once_with(
        query="Python programming", user_id="2", k=10, fetch_k=20
    )

    mock_reranker.assert_called_once()


@patch("backend.rag.chain.summarize_conversation", return_value="")
@patch("backend.rag.chain.rewrite_question", return_value="Python")
@patch("backend.rag.chain.rerank_documents")
@patch("backend.rag.chain.hybrid_search")
def test_retrieve_documents_returns_empty_when_no_results(
    mock_hybrid, mock_reranker, mock_rewrite, mock_summary
):

    from backend.rag.chain import retrieve_documents

    mock_hybrid.return_value = []

    results, query = retrieve_documents("What is Python?", [], "", user_id="2")

    assert results == []
    assert query == "Python"

    mock_reranker.assert_not_called()


@patch("backend.rag.chain.get_llm")
@patch("backend.rag.chain.retrieve_documents")
def test_ask_question_returns_generated_answer(mock_retrieve, mock_get_llm):

    doc = Document(
        page_content="Python is a programming language.",
        metadata={"source": "python_notes.pdf", "page": 0},
    )

    mock_retrieve.return_value = ([(doc, 2.5)], "What is Python?")

    mock_get_llm.return_value.invoke.return_value.content = (
        "Python is a programming language."
    )

    result = ask_question("What is Python?", user_id="2")

    assert result["answer"] == "Python is a programming language."

    assert result["sources"] == [
        {"file": "python_notes.pdf", "page": 1, "rerank_score": 2.5}
    ]

    mock_retrieve.assert_called_once()
    mock_get_llm.return_value.invoke.assert_called_once()


@patch("backend.rag.chain.get_llm")
def test_rewrite_question_switches_to_latest_topic(mock_get_llm):

    mock_get_llm.return_value.invoke.return_value.content = (
        "Explain the data types of Python."
    )

    chat_history = [
        {"role": "user", "content": "What is prompting?"},
        {
            "role": "assistant",
            "content": "Prompting gives instructions to a language model.",
        },
        {"role": "user", "content": "Explain its types."},
        {"role": "assistant", "content": "There are different types of prompting."},
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
    ]

    result = rewrite_question(
        question="Explain its data types.",
        chat_history=chat_history,
        history_text=build_history_text(chat_history),
    )

    assert result == "Explain the data types of Python."


def test_rag_prompt_contains_grounding_rules():

    messages = rag_prompt.format_messages(
        chat_history="",
        context="Python is a programming language.",
        question="What is Python?",
    )

    prompt_text = messages[0].content

    assert "ONLY the information explicitly supported" in prompt_text

    assert "Never invent facts" in prompt_text

    assert "Never use outside knowledge" in prompt_text

    assert "previous assistant answers as evidence" in prompt_text

    assert (
        "I could not find this information in your uploaded documents." in prompt_text
    )

    assert "conflicting information" in prompt_text


def test_stream_answer_falls_back_to_ollama_on_rate_limit(monkeypatch):

    class FakeRateLimitError(Exception):
        pass

    class FakeGroq:
        def stream(self, messages):
            raise FakeRateLimitError("Groq rate limit exceeded")

    class FakeOllama:
        def stream(self, messages):
            yield MagicMock(content="Ollama ")
            yield MagicMock(content="fallback works")

    monkeypatch.setattr(rag_chain, "RateLimitError", FakeRateLimitError)

    monkeypatch.setattr(
        rag_chain,
        "prepare_streaming_answer",
        lambda *args, **kwargs: (FakeGroq(), [{"source": "test.pdf"}], "Test messages"),
    )

    monkeypatch.setattr(rag_chain, "get_ollama_llm", lambda: FakeOllama())

    events = list(rag_chain.stream_answer(question="Test question", user_id="1"))

    assert events[0]["type"] == "sources"
    assert events[0]["sources"] == [{"source": "test.pdf"}]

    tokens = [event["content"] for event in events if event["type"] == "token"]

    assert "".join(tokens) == "Ollama fallback works"


def test_stream_answer_uses_groq_when_available(monkeypatch):

    class FakeGroq:
        def stream(self, messages):
            yield MagicMock(content="Groq ")
            yield MagicMock(content="works")

    monkeypatch.setattr(
        rag_chain,
        "prepare_streaming_answer",
        lambda *args, **kwargs: (FakeGroq(), [{"source": "test.pdf"}], "Test messages"),
    )

    def unexpected_fallback():
        raise AssertionError("Ollama should not be called")

    monkeypatch.setattr(rag_chain, "get_ollama_llm", unexpected_fallback)

    events = list(rag_chain.stream_answer(question="Test question", user_id="1"))

    tokens = [event["content"] for event in events if event["type"] == "token"]

    assert "".join(tokens) == "Groq works"
