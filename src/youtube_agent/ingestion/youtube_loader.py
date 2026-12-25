
from collections.abc import Iterator, Sequence
import re

from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from youtube_transcript_api import YouTubeTranscriptApi


from urllib.parse import urlparse, parse_qs


def extract_video_id(url: str) -> str:
    parsed = urlparse(url)

    if parsed.hostname in ("youtu.be", "www.youtu.be"):
        return parsed.path.strip("/")

    if parsed.hostname in (
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
    ):
        return parse_qs(parsed.query).get("v", [""])[0]

    raise ValueError("Invalid YouTube URL")

# logger = logging.getLogger(__name__)

class YouTubeTranscriptLoader(BaseLoader):

    def __init__(
        self,
        video_id: str,
        languages: Sequence[str] = ("en","hi")
    ):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
            raise ValueError("Invalid YouTube video ID")

        # if not languages or any(not lang.strip() for lang in languages):
        #     raise ValueError("At least one valid language is required")

        self.video_id = video_id
        self.languages = tuple(languages)

    def load_documents(self) -> Iterator[Document]:

        try:
            transcript = YouTubeTranscriptApi().fetch(
                self.video_id,
                languages=self.languages
            )

        except Exception as exc:
            # logger.exception(
            #     "Failed to fetch transcript for video: %s",
            #     self.video_id
            # )

            raise ValueError(
                f"Unable to load transcript for video: {self.video_id}"
            ) from exc

        source = f"https://www.youtube.com/watch?v={self.video_id}"

        count = 0

        for index, snippet in enumerate(transcript):

            text = snippet.text.strip()

            if not text:
                continue

            document = Document(
                page_content=text,
                metadata={
                    "video_id": self.video_id,
                    "source": source,
                    "start": snippet.start,
                    "duration": snippet.duration,
                    "end": snippet.start + snippet.duration,
                    "language": transcript.language_code,
                    "is_generated": transcript.is_generated,
                    "segment_index": index
                }
            )

            count += 1
            yield document

        if count == 0:
            raise ValueError(
                f"No transcript content found for video: {self.video_id}"
            )
