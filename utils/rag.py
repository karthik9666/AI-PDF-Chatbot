from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from utils.chatbot import get_llm


def get_rag_chain(retriever):

    prompt = ChatPromptTemplate.from_template(
        """
You are an AI assistant.

Answer ONLY from the given PDF context.

If the answer is not present in the PDF, simply say:

"I couldn't find that information in the uploaded document."

Context:
{context}

Question:
{question}
"""
    )

    llm = get_llm()

    chain = (
        {
            "context": retriever,
            "question": lambda x: x,
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain