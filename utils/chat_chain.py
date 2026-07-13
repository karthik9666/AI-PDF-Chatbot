from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from utils.chatbot import get_llm


def create_chat_chain(retriever):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_template("""
You are an AI assistant.

Answer the user's question ONLY using the provided PDF context.

If the answer is not found in the context, reply:

"I couldn't find that information in the uploaded PDF."

Context:
{context}

Question:
{question}
""")

    chain = (
        {
            "context": retriever,
            "question": lambda x: x
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain