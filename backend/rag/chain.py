import backend.rag.chain as rag_chain
import os
import logging
from groq import RateLimitError

from backend.retrieval.hybrid_search import hybrid_search
from backend.reranking.reranker import rerank_documents
from backend.services.llm_service import get_llm, get_ollama_llm
import backend.rag.chain as rag_chain
from backend.rag.prompt import (
    rag_prompt,
    question_rewrite_prompt,
    conversation_summary_prompt,
)

logger = logging.getLogger(__name__)


def get_message_value(message, key, default=""):
    if hasattr(message, key):
        return getattr(message, key)
    return message.get(key, default)


def build_history_text(chat_history, max_messages=10, max_chars=1500):

    history_parts = []

    for message in chat_history[-max_messages:]:

        role = get_message_value(message, "role", "")
        content = get_message_value(message, "content", "")

        if role not in ["user", "assistant"]:
            continue

        if not content or not content.strip():
            continue

        # Limit the size of individual messages
        content = content.strip()[:max_chars]

        history_parts.append(f"{role.capitalize()}: {content}")

    return "\n".join(history_parts)


def summarize_conversation(chat_history, existing_summary=""):
    if not chat_history:
        return existing_summary or ""

    history_parts = []

    for message in chat_history:

        role = get_message_value(message, "role", "")
        content = get_message_value(message, "content", "")

        if role not in ["user", "assistant"]:
            continue

        if not content or not content.strip():
            continue

        history_parts.append(f"{role.capitalize()}: {content.strip()}")

    if not history_parts:
        return existing_summary or ""

    new_messages_text = "\n".join(history_parts)

    try:
        messages = conversation_summary_prompt.format_messages(
            existing_summary=existing_summary, new_messages=new_messages_text
        )

        response = get_llm().invoke(messages)

        updated_summary = response.content.strip()

        logger.debug("Updated conversation summary:\n%s", updated_summary)
        return updated_summary or existing_summary

    except Exception as error:

        logger.exception("Conversation summarization failed")

        return existing_summary or ""


def rewrite_question(question, chat_history, history_text, conversation_summary=""):

    previous_user_question = any(
        get_message_value(message, "role") == "user" for message in chat_history
    )

    if not previous_user_question:
        return question

    combined_history = ""

    if conversation_summary:
        combined_history += (
            "EARLIER CONVERSATION SUMMARY:\n" + conversation_summary + "\n\n"
        )

    if history_text:
        combined_history += "RECENT CONVERSATION:\n" + history_text

    messages = question_rewrite_prompt.format_messages(
        chat_history=combined_history, question=question
    )

    response = get_llm().invoke(messages)

    rewritten_question = response.content.strip()

    logger.debug("Question rewriting completed.")

    return rewritten_question or question


def retrieve_documents(
    question, chat_history, history_text, user_id, conversation_summary=""
):

    # Summarize older conversation messages
    older_history = chat_history[:-10]

    conversation_summary = summarize_conversation(older_history)

    # Rewrite the latest question using conversation context
    retrieval_query = rewrite_question(
        question, chat_history, history_text, conversation_summary
    )

    logger.debug("Original question: %s", question)
    logger.debug("Conversation summary: %s", conversation_summary)
    logger.debug("Final retrieval query: %s", retrieval_query)

    hybrid_results = hybrid_search(
        query=retrieval_query, user_id=user_id, k=10, fetch_k=20
    )

    logger.debug("Hybrid results: %d", len(hybrid_results))

    if not hybrid_results:
        logger.debug("No hybrid results found.")
        return [], retrieval_query

    reranked_results = rerank_documents(
        question=retrieval_query, documents=hybrid_results, top_k=5
    )

    logger.debug("Reranked results: %d", len(reranked_results))

    for doc, score in reranked_results:
        logger.debug("Rerank score: %s", score)

    return reranked_results, retrieval_query


def prepare_sources(reranked_results):
    context_parts = []
    sources = []

    for doc, score in reranked_results:
        context_parts.append(doc.page_content)

        source_path = doc.metadata.get("source", "Unknown")
        filename = os.path.basename(source_path)

        raw_page = doc.metadata.get("page")
        page_number = int(raw_page) + 1 if raw_page is not None else "Unknown"

        source = {
            "file": filename,
            "page": page_number,
            "rerank_score": round(float(score), 5),
        }

        if source not in sources:
            sources.append(source)

    context = "\n\n".join(context_parts)

    return context, sources


def ask_question(question, chat_history=None, user_id=None):

    if user_id is None:
        raise ValueError("user_id is required for document retrieval.")

    chat_history = chat_history or []
    logger.debug("Processing question with %d history messages.", len(chat_history))
    history_text = build_history_text(chat_history)

    reranked_results, retrieval_query = retrieve_documents(
        question, chat_history, history_text, user_id
    )

    if not reranked_results:
        return {
            "answer": "I could not find sufficiently relevant information in your uploaded documents.",
            "sources": [],
        }

    context, sources = prepare_sources(reranked_results)

    messages = rag_prompt.format_messages(
        context=context, question=question, chat_history=history_text
    )

    try:
        response = get_llm().invoke(messages)

    except RateLimitError:
        logger.warning("Groq rate limit exceeded. Switching to Ollama.")

        fallback_llm = get_ollama_llm()
        response = fallback_llm.invoke(messages)

        logger.info("Ollama fallback successful.")

    return {"answer": response.content, "sources": sources}


def prepare_streaming_answer(
    question, chat_history=None, user_id=None, conversation_summary=""
):
    logger.debug("Preparing streaming answer.")
    if user_id is None:
        raise ValueError("user_id is required for document retrieval.")

    chat_history = chat_history or []
    history_text = build_history_text(chat_history)

    reranked_results, retrieval_query = retrieve_documents(
        question, chat_history, history_text, user_id, conversation_summary
    )

    if not reranked_results:
        return (
            None,
            [],
            "I could not find sufficiently relevant information in your uploaded documents.",
        )

    context, sources = prepare_sources(reranked_results)

    messages = rag_prompt.format_messages(
        context=context, question=question, chat_history=history_text
    )

    return get_llm(), sources, messages


def stream_answer(question, chat_history=None, user_id=None, conversation_summary=""):

    llm, sources, messages = prepare_streaming_answer(
        question,
        chat_history=chat_history,
        user_id=user_id,
        conversation_summary=conversation_summary,
    )

    if llm is None:
        yield {"type": "sources", "sources": []}
        yield {"type": "token", "content": messages}
        return

    yield {"type": "sources", "sources": sources}

    generated_content = False

    try:
        for chunk in llm.stream(messages):
            content = chunk.content

            if isinstance(content, str) and content:
                generated_content = True
                yield {"type": "token", "content": content}

    except RateLimitError:

        # Avoid restarting the response if Groq
        # has already sent some content.
        if generated_content:
            raise

        logger.warning(
            "Groq rate limit exceeded during streaming. " "Switching to Ollama."
        )

        fallback_llm = get_ollama_llm()

        for chunk in fallback_llm.stream(messages):
            content = chunk.content

            if isinstance(content, str) and content:
                yield {"type": "token", "content": content}

        logger.info("Ollama streaming fallback successful.")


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
