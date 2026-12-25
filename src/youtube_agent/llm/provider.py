from functools import lru_cache

from langchain_ollama import ChatOllama

from langchain_ollama import OllamaEmbeddings
from youtube_agent.config.settings import settings


@lru_cache(maxsize=1)   # Cache the result of this function to avoid creating multiple instances of ChatOllama
def get_chat_model() -> ChatOllama:

    chat_model=ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_base_url,
        temperature=0
    )
    return  chat_model



@lru_cache(maxsize=1)
def get_embedding_model() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )
