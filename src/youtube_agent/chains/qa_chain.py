
from operator import itemgetter

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

from youtube_agent.llm.provider import get_chat_model
from youtube_agent.retrieval.retriever import get_retriever


def format_docs(documents):
    return "\n\n".join(
        f"Timestamp: {doc.metadata.get('start', 'Unknown')}s\n"
        f"{doc.page_content}"
        for doc in documents
    )


def create_qa_chain(vector_store):
    retriever = get_retriever(vector_store)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a helpful YouTube video assistant.

            Use the video context and conversation history to answer.
            Answer using only information supported by the video context.
            If the answer is unavailable, say you couldn't find enough
            information in the video.

            Video Context:
            {context}
            """
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])

    parallel_chain = RunnableParallel(
        context=RunnableLambda(
            lambda x: retriever.invoke(x["question"])
        ) | format_docs,
        question=itemgetter("question"),
        chat_history=itemgetter("chat_history"),
    )

    return parallel_chain | prompt | get_chat_model() | StrOutputParser()
