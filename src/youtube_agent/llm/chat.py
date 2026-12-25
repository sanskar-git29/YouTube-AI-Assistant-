
from youtube_agent.chains.qa_chain import create_qa_chain

from langchain_core.messages import HumanMessage, AIMessage
def start_chat(vector_store):

    qa_chain = create_qa_chain(vector_store)

    chat_history = []

    print("\nVideo is ready! Ask me anything.")
    print("Type 'exit' to end the conversation.")

    while True:
        question = input("\n\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nAI: Goodbye!")
            break

        if not question:
            continue

        # history = "\n".join(chat_history)

        print("\nAI: ", end="", flush=True)

        answer = ""

        

        for chunk in qa_chain.stream({

            "question": question,
            "chat_history": chat_history
        }):
            print(chunk, end="", flush=True)
            answer += chunk

        # Maintain history in memory

        
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))
        # chat_history.append(AIMessage(content=answer))
     

    print("\n\nConversation ended.")
    print("\nFinal Chat History:")
    for i, message in enumerate(chat_history):
        role = "You" if isinstance(message, HumanMessage) else "AI"
        print(f"{role}: {message.content}")