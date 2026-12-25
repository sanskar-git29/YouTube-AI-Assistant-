# YouTube AI Assistant

A terminal-based YouTube video question-answering application built with
**Python, LangChain, Ollama, and ChromaDB**.

The application takes a YouTube video URL or video ID, loads its
transcript, splits the transcript into smaller chunks, creates
embeddings, stores those embeddings in ChromaDB, and lets you ask
questions about the video.

The language model answers using the retrieved video context and the
conversation history.

> **Project status:** This README describes the current project design
> and setup. Some production improvements---such as robust retries,
> duplicate-ingestion prevention, async execution, and persistent chat
> history---may still be future work.

------------------------------------------------------------------------

## Table of Contents

-   [Features](#features)
-   [How It Works](#how-it-works)
-   [Application Flow](#application-flow)
-   [Technology Stack](#technology-stack)
-   [Project Structure](#project-structure)
-   [Prerequisites](#prerequisites)
-   [Installation and Setup](#installation-and-setup)
-   [Environment Variables](#environment-variables)
-   [Run the Application](#run-the-application)
-   [How the RAG Pipeline Works](#how-the-rag-pipeline-works)
-   [Conversation History](#conversation-history)
-   [Troubleshooting](#troubleshooting)
-   [Future Improvements](#future-improvements)

------------------------------------------------------------------------

## Features

-   Accepts a YouTube video URL or video ID.
-   Extracts the video ID before loading the transcript.
-   Loads transcript segments using `youtube-transcript-api`.
-   Converts transcript segments into LangChain documents.
-   Splits transcript documents into smaller chunks.
-   Generates embeddings using Ollama.
-   Stores transcript embeddings locally with ChromaDB.
-   Retrieves relevant transcript chunks for each question.
-   Uses conversation history represented by LangChain `HumanMessage`
    and `AIMessage` objects.
-   Streams model responses in the terminal.
-   Uses a local Ollama model, so chat generation and embeddings can run
    locally.

## How It Works

This project follows the **Retrieval-Augmented Generation (RAG)**
approach.

Instead of sending the entire video transcript to the language model for
every question, the application:

1.  Loads the video's transcript.
2.  Splits it into smaller chunks.
3.  Converts each chunk into a numerical vector (embedding).
4.  Stores the vectors in ChromaDB.
5.  Searches for the most relevant chunks when a user asks a question.
6.  Sends the retrieved context, current question, and conversation
    history to the chat model.
7.  Streams the generated answer back to the terminal.

The model is instructed to answer using information supported by the
retrieved video context. If the context does not contain the answer, it
should say that it could not find enough information in the video.

## Application Flow

``` mermaid
flowchart TD
    A([Start application]) --> B[Enter YouTube URL or video ID]
    B --> C[Extract and validate video ID]
    C --> D[Load YouTube transcript]
    D --> E[Convert transcript to LangChain Documents]
    E --> F[Split documents into chunks]
    F --> G[Create embeddings with Ollama]
    G --> H[Store vectors in ChromaDB]
    H --> I[Start interactive chat]
    I --> J[User asks a question]
    J --> K[Retrieve relevant chunks from ChromaDB]
    K --> L[Build prompt with context, history and question]
    L --> M[Chat model generates a streamed answer]
    M --> N[Print answer in terminal]
    N --> O[Append HumanMessage and AIMessage to history]
    O --> P{User wants to exit?}
    P -- No --> J
    P -- Yes --> Q([End])
```

### Main stages

  -----------------------------------------------------------------------
  Stage                               Responsibility
  ----------------------------------- -----------------------------------
  Input                               Accepts a YouTube URL or video ID.

  Transcript ingestion                Fetches transcript segments and
                                      creates LangChain documents.

  Processing                          Splits transcript documents into
                                      chunks.

  Embeddings                          Converts text chunks into vectors
                                      using Ollama.

  Vector storage                      Persists transcript vectors in
                                      ChromaDB.

  Retrieval                           Finds chunks relevant to the
                                      current question.

  QA chain                            Combines retrieved context,
                                      conversation history, and the
                                      question.

  Chat                                Streams the answer and maintains
                                      in-memory conversation history.
  -----------------------------------------------------------------------

## Technology Stack

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python 3.12+                        Main programming language

  uv                                  Python project and dependency
                                      management

  LangChain                           Document, prompt, model, and
                                      runnable orchestration

  youtube-transcript-api              Fetches YouTube transcript segments

  Ollama                              Runs chat and embedding models
                                      locally

  `qwen3.5:4b`                        Configured chat model

  `nomic-embed-text`                  Configured embedding model

  ChromaDB                            Local vector database

  Rich                                Colored and readable terminal
                                      logging (if installed and
                                      configured)
  -----------------------------------------------------------------------

## Project Structure

The following represents the intended application layout. Your local
project may contain additional files.

``` text
langchain_basic/
├── data/
│   └── chroma/                  # Persistent ChromaDB data
├── src/
│   └── youtube_agent/
│       ├── __init__.py
│       ├── main.py               # Application entry point
│       ├── config/
│       │   ├── __init__.py
│       │   └── settings.py       # Pydantic environment settings
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── provider.py       # Ollama chat model provider
│       │   └── chat.py           # Interactive terminal chat loop
│       ├── ingestion/
│       │   ├── __init__.py
│       │   └── youtube_loader.py # Transcript loading and video ID extraction
│       ├── processing/
│       │   ├── __init__.py
│       │   └── splitter.py       # Transcript chunking
│       ├── embeddings/
│       │   ├── __init__.py
│       │   └── provider.py       # Ollama embedding provider
│       ├── vectorstore/
│       │   ├── __init__.py
│       │   └── chroma.py         # ChromaDB creation and loading
│       ├── retrieval/
│       │   ├── __init__.py
│       │   └── retriever.py      # Relevant chunk retrieval
│       ├── chains/
│       │   ├── __init__.py
│       │   └── qa_chain.py       # RAG prompt and chain
│       ├── exceptions/           # Application-specific exceptions, if configured
│       └── utils/                # Shared utilities, if configured
├── .env                         # Local environment variables (do not commit)
├── .env.example                 # Example environment variable names
├── .gitignore
├── pyproject.toml
└── uv.lock
```

## Prerequisites

Install the following before setting up the project:

1.  **Python 3.12 or newer**
2.  **uv** --- Python package and project manager
3.  **Ollama** --- local model runtime
4.  **Git**

Check your installations:

``` bash
python --version
uv --version
ollama --version
git --version
```

### Install Ollama models

Start Ollama, then pull the models used by the default configuration:

``` bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

Check that the models are available:

``` bash
ollama list
```

The Ollama server normally listens at:

``` text
http://localhost:11434
```

If Ollama is not running, start it using your operating system's Ollama
service or run:

``` bash
ollama serve
```

Keep the Ollama server running while using the application.

## Installation and Setup

### 1. Clone the repository

Replace the placeholder with your repository's actual Git URL:

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd langchain_basic
```

For example, if the repository is hosted on GitHub:

``` bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/<YOUR_REPOSITORY>.git
cd <YOUR_REPOSITORY>
```

### 2. Create the virtual environment

If the project already contains `pyproject.toml` and `uv.lock`, install
its dependencies with:

``` bash
uv sync
```

`uv sync` creates or updates the project's virtual environment and
installs the dependencies declared in the project files.

If you are setting up the project without an existing lock file,
initialize the environment and add the dependencies used by the
application. The exact package list should match your `pyproject.toml`.

Typical packages for this project include:

``` bash
uv add langchain langchain-core langchain-ollama langchain-chroma
uv add youtube-transcript-api pydantic pydantic-settings
```

If you use Rich for terminal output:

``` bash
uv add rich
```

### 3. Configure environment variables

Create a `.env` file in the project root:

``` bash
touch .env
```

Add the variables described in the next section. Do not commit `.env` to
Git.

### 4. Check the project configuration

Make sure the package is available under `src/youtube_agent` and that
package directories contain `__init__.py` files where required.

Run the application from the project root so the `.env` file and
relative data paths resolve as expected.

## Environment Variables

The application uses Pydantic Settings to read configuration from
environment variables and the `.env` file.

Create a `.env` file:

``` env

OLLAMA_BASE_URL=http://localhost:11434
CHAT_MODEL=qwen3.5:4b
EMBEDDING_MODEL=nomic-embed-text
```

  --------------------------------------------------------------------------
  Variable                Description             Example
  ----------------------- ----------------------- --------------------------

  `OLLAMA_BASE_URL`       Base URL of the running `http://localhost:11434`
                          Ollama server.          

  `CHAT_MODEL`            Ollama model used to    `qwen3.5:4b`
                          generate chat answers.  

  `EMBEDDING_MODEL`       Ollama model used to    `nomic-embed-text`
                          create and query        
                          embeddings.             
  --------------------------------------------------------------------------

### Important notes

-   The names in `.env` must match the Pydantic Settings field names
    (case-insensitive by default).
-   The `.env` file should be located in the working directory from
    which the application is launched, unless your settings explicitly
    configure another path.
-   Never commit API keys or secrets.
-   The `youtube-transcript-api` library can fetch transcripts without a
    YouTube Data API key in its basic usage. However, if your current
    `Settings` class declares `youtube_api_key` as required, Pydantic
    will still require the variable during settings initialization.
    Confirm whether your application uses that key; if it does not, you
    can make the field optional or remove it from settings.

A safe `.gitignore` should include:

``` gitignore
.env
.venv/
__pycache__/
*.py[cod]
data/chroma/
```

Do not ignore `.env.example`. It should contain variable names and safe
placeholder values, never real secrets.

## Run the Application

Make sure Ollama is running and the required models have been pulled.

From the project root, run:

``` bash
uv run python -m youtube_agent.main
```

The application will:

1.  Ask for a YouTube URL or video ID.
2.  Extract the video ID.
3.  Load the transcript.
4.  Split the transcript into chunks.
5.  Create or populate the ChromaDB collection.
6.  Start the interactive chat.

Example interaction:

``` text
Welcome to YouTube AI Assistant!

Enter YouTube video ID: https://www.youtube.com/watch?v=VIDEO_ID

Video is ready! Ask me anything.
Type 'exit' to end the conversation.

You: What is the main topic of this video?

AI: The video discusses ...

You: Explain the second concept.

AI: ...

You: exit

AI: Goodbye!
```

The example output is illustrative; actual answers depend on the video's
transcript and the retrieved chunks.

## How the RAG Pipeline Works

### 1. Transcript loading

The transcript loader uses `youtube-transcript-api` to fetch transcript
segments for the selected video.

A segment generally contains text and timing information such as its
start time and duration.

The loader converts transcript segments into LangChain `Document`
objects. The document's `page_content` contains text, while `metadata`
can store information such as:

-   Video ID
-   Transcript source
-   Start time
-   Duration and end time
-   Language
-   Whether the transcript was auto-generated
-   Segment index

### 2. Text splitting

A full transcript can be too large to use as one retrieval unit.

The splitter combines transcript text into smaller chunks. Smaller
chunks help the retriever find focused parts of the video instead of
returning the entire transcript.

Chunk size and overlap affect retrieval quality. They should be tuned
and tested against representative videos.

### 3. Embedding generation

An embedding model converts each text chunk into a vector: a numerical
representation of its semantic meaning.

This project uses the Ollama embedding model configured by
`EMBEDDING_MODEL`, which defaults to:

``` text
nomic-embed-text
```

ChromaDB uses the configured embedding function when documents are added
and when a similarity search is performed.

### 4. Vector storage

The application stores transcript chunks and their embeddings in
ChromaDB.

The collection name is based on the video ID:

``` python
collection_name = f"youtube_{video_id}"
```

The configured persistence directory is local to the project (for
example, `data/chroma`).

ChromaDB persistence allows transcript vectors to remain available after
the application exits, provided the same persistence directory and
collection are reused.

**Implementation note:** Creating a collection repeatedly with
`from_documents` can insert duplicate chunks if existing records are not
checked or stable IDs are not supplied. A production implementation
should handle collection reuse and document IDs explicitly.

### 5. Retrieval

When a user asks a question, the retriever searches ChromaDB for the
most similar transcript chunks.

The retriever is configured with a top-k value (for example, `k=4`),
which controls how many chunks are returned.

The retrieved chunks are formatted and passed to the language model as
video context.

### 6. Prompt construction and answer generation

The QA prompt includes:

-   The retrieved video context
-   The conversation history
-   The current user question

The prompt uses `MessagesPlaceholder` for conversation history. The
history is passed as a list of LangChain message objects, not as a
string.

The chat model is configured by `CHAT_MODEL` and streams its answer to
the terminal.

The prompt instructs the model not to invent information that is absent
from the supplied video context.

## Conversation History

Conversation history is maintained in memory using LangChain message
classes:

``` python
from langchain_core.messages import HumanMessage, AIMessage

chat_history = []

chat_history.append(HumanMessage(content=question))
chat_history.append(AIMessage(content=answer))
```

The history is passed directly to the QA chain:

``` python
qa_chain.stream({
    "question": question,
    "chat_history": chat_history,
})
```

The prompt includes:

``` python
MessagesPlaceholder(variable_name="chat_history")
```

This allows the model to see earlier user and assistant messages in the
current session.

**Current limitation:** The chat history is in memory only. It is reset
when the application restarts and is not stored in ChromaDB. ChromaDB
stores transcript chunks, not conversation messages.

Also, if retrieval uses only the current question, follow-up questions
such as "What happened next?" may not retrieve the right transcript
chunks. A future question-rewriting step can use conversation history to
turn follow-up questions into standalone retrieval queries.

## Troubleshooting

### Ollama connection refused

Check that Ollama is running:

``` bash
ollama list
```

Check the configured base URL:

``` env
OLLAMA_BASE_URL=http://localhost:11434
```

Start the Ollama server if needed:

``` bash
ollama serve
```

### Model not found

Pull the configured model:

``` bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

Make sure the model names in `.env` match the names shown by:

``` bash
ollama list
```

### Pydantic says `YOUTUBE_API_KEY` is missing

Check that:

-   `.env` exists in the project root.
-   The variable is spelled `YOUTUBE_API_KEY`.
-   The application is launched from the project root.
-   The Pydantic Settings model uses the expected environment
    configuration.

If the transcript loader does not use a YouTube API key, consider making
that settings field optional rather than requiring an unused secret.

### Transcript unavailable

A video may not have captions available in a supported language, or
transcript access may fail due to video restrictions or library/network
issues.

Try another video with available captions. The application should
display a useful error instead of an unhandled traceback.

### ChromaDB readonly database error

Check that the application user can write to the persistence directory:

``` bash
mkdir -p data/chroma
```

Check ownership and permissions:

``` bash
ls -ld data data/chroma
```

Make sure another process is not interfering with the same database
files. Avoid running the application with inconsistent users or
permissions.

### `chat_history` must be a list of base messages

`MessagesPlaceholder` expects a list of LangChain message objects.

Correct:

``` python
chat_history = [
    HumanMessage(content="What is the topic?"),
    AIMessage(content="The video is about ..."),
]
```

Incorrect:

``` python
chat_history = ""
```

Pass the list directly to the chain. Do not convert it into a string
before passing it to `MessagesPlaceholder`.

## Future Improvements

Potential next steps for making the application more production-ready:

-   Add structured error handling for transcript, embedding,
    vector-store, and model failures.
-   Add retries and timeouts for operations that can fail temporarily.
-   Add duplicate-ingestion prevention using stable chunk IDs.
-   Reuse existing ChromaDB collections for videos already processed.
-   Add async execution where the underlying libraries support it.
-   Add question rewriting for context-aware follow-up retrieval.
-   Add configurable chunk size, overlap, and retrieval top-k.
-   Add tests for transcript loading, splitting, retrieval, and chain
    behavior.
-   Add persistent conversation storage if users need sessions to
    survive restarts.
-   Add a web interface or API around the existing pipeline.

------------------------------------------------------------------------

## Contributing

1.  Fork the repository.
2.  Create a feature branch.
3.  Make focused changes.
4.  Run the application and relevant tests.
5.  Submit a pull request describing the change.

## License

Add a license before distributing this project publicly. Until a license
is included, the repository's reuse terms are not explicitly granted.