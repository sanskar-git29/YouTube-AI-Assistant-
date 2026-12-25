
from pathlib import Path
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_chroma import Chroma

from youtube_agent.embeddings.provider import get_embedding_model


PERSIST_DIRECTORY = Path("data/chroma")


def create_vector_store(
    documents: Sequence[Document],
    collection_name: str = "youtube_transcripts",
) -> Chroma:

    if not documents:
        raise ValueError("No documents provided to create vector store")

    vector_store = Chroma.from_documents(
        documents=list(documents),
        embedding=get_embedding_model(),
        collection_name=collection_name,
        persist_directory=str(PERSIST_DIRECTORY),
    )

    return vector_store


def load_vector_store(
    collection_name: str = "youtube_transcripts",
) -> Chroma:

    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=str(PERSIST_DIRECTORY),
    )
