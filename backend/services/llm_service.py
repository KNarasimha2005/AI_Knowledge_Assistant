import os
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq

load_dotenv()


def get_llm():

    provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    # Ollama configuration
    if provider == "ollama":

        model = os.getenv("OLLAMA_MODEL", "llama3.2")

        return ChatOllama(model=model, temperature=0, streaming=True)

    # Groq configuration
    elif provider == "groq":

        api_key = os.getenv("GROQ_API_KEY")

        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing in your .env file")

        return ChatGroq(model=model, api_key=api_key, temperature=0, streaming=True)

    else:
        raise ValueError("Invalid LLM_PROVIDER. Choose ollama or groq.")


# ==========================================
# OLLAMA FALLBACK LLM
# ==========================================


def get_ollama_llm():

    model = os.getenv("OLLAMA_MODEL", "llama3.2")

    return ChatOllama(model=model, temperature=0, streaming=True)
