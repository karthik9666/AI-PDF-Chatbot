import uuid

from langchain_chroma import Chroma
from utils.embeddings import get_embedding_model


def create_vector_store(chunks):

    embedding_model = get_embedding_model()

    persist_directory = f"./vector_db/{uuid.uuid4()}"

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory
    )

    return vector_db