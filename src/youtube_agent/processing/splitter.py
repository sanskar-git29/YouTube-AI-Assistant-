
from collections.abc import Sequence
from langchain_core.documents import Document


def split_transcript_documents(
    documents: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:

    if chunk_overlap >= chunk_size or chunk_overlap < 0:
        raise ValueError("Invalid chunk_overlap")

    chunks = []
    current_text = ""
    chunk_start = 0
    chunk_end = 0
    current_metadata = {}

    for doc in documents:
        text = doc.page_content.strip()

        if not text:
            continue

        if len(current_text) + len(text) + (1 if current_text else 0) <= chunk_size:

            if not current_text:
                chunk_start = doc.metadata["start"]
                current_metadata = doc.metadata.copy()

            current_text += " " + text if current_text else text
            chunk_end = doc.metadata["end"]

        else:
            if current_text:
                current_metadata.update({
                    "start": chunk_start,
                    "end": chunk_end,
                    "duration": chunk_end - chunk_start,
                })

                chunks.append(
                    Document(
                        page_content=current_text,
                        metadata=current_metadata.copy(),
                    )
                )

            # Keep the last part of the previous chunk as overlap.
            overlap_text = current_text[-chunk_overlap:] if chunk_overlap else ""

            current_text = overlap_text + " " + text if overlap_text else text

            chunk_start = doc.metadata["start"]
            chunk_end = doc.metadata["end"]
            current_metadata = doc.metadata.copy()

    if current_text:
        current_metadata.update({
            "start": chunk_start,
            "end": chunk_end,
            "duration": chunk_end - chunk_start,
        })

        chunks.append(
            Document(
                page_content=current_text,
                metadata=current_metadata.copy(),
            )
        )

    return chunks
