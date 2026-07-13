from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from utils.chatbot import get_llm
from utils.retriever import get_retriever


def create_rag_chain(vector_db, provider):

    llm = get_llm(provider)
    retriever = get_retriever(vector_db)

    prompt = ChatPromptTemplate.from_template(
        """
You are an intelligent AI PDF Assistant.

Your job is to answer questions ONLY using the uploaded PDF and the conversation history.

Guidelines:

1. Read the conversation history before answering.
2. Use the PDF context as your primary source.
3. If the answer is not available in the PDF, reply exactly:

"I couldn't find that information in the uploaded PDF."

4. Never invent facts.
5. Keep answers clear and well-structured.
6. Use bullet points whenever appropriate.
7. If the user asks for:
   - Summary → provide a concise summary.
   - Explanation → explain simply.
   - List → return a numbered list.
   - Comparison → use a table whenever possible.
8. If page numbers are available, naturally mention them in your answer.
9. Keep the response professional and easy to read.
10. Do not mention the internal context or retrieval process.

Conversation History:
{history}

PDF Context:
{context}

Question:
{question}

Answer:
"""
    )

    chain = (
        prompt
        | llm
        | StrOutputParser()
    )

    return {
        "chain": chain,
        "retriever": retriever
    }