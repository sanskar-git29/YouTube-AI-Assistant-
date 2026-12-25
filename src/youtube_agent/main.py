
from youtube_agent.llm.chat import start_chat
from youtube_agent.vectorstore.chroma import create_vector_store
from youtube_agent.ingestion.youtube_loader import YouTubeTranscriptLoader, extract_video_id
from youtube_agent.processing.splitter import split_transcript_documents


def main():

    print("Welcome to YouTube AI Assistant!")

    url = input("\nEnter YouTube video ID: ").strip()

    video_id=extract_video_id(url)
    print(f"\nExtracted Video ID: {video_id}")

    print("\nLoading transcript...")

    loader = YouTubeTranscriptLoader(video_id)
    documents = loader.load_documents()

    print("Splitting transcript...")

    chunks = split_transcript_documents(documents)

    print("Creating vector database...")

    vector_store = create_vector_store(
        documents=chunks,
        collection_name=f"youtube_{video_id}",
    )

    start_chat(vector_store)


if __name__ == "__main__":
    main()
