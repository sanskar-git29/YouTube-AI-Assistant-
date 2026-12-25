from functools import lru_cache
from langchain_ollama import OllamaEmbeddings

from youtube_agent.config.settings import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )