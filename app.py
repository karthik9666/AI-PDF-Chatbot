import streamlit as st
import time

from utils.pdf_loader import load_pdf
from utils.text_splitter import split_documents
from utils.vector_store import create_vector_store
from utils.rag_chain import create_rag_chain

st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI PDF Chatbot")

# ----------------------------
# Session State
# ----------------------------

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None

if "page_count" not in st.session_state:
    st.session_state.page_count = 0
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "provider" not in st.session_state:
    st.session_state.provider = "Groq"
# ----------------------------
# Upload PDF
# ----------------------------

provider = st.radio(
    "🤖 Select AI Model",
    ["Groq", "Gemini"],
    index=0 if st.session_state.provider == "Groq" else 1
)

st.session_state.provider = provider

with st.sidebar:
    st.header("⚙️ Settings")
    uploaded_file = st.file_uploader(
        "📂 Upload PDF",
        type=["pdf"]
    )
    st.divider()

    st.subheader("🤖 Model")

    if st.session_state.provider == "Groq":
        st.write("Groq - Llama 3.3 70B")
    else:
        st.write("Gemini Flash")

    st.subheader("🧠 Embedding")

    st.write("Gemini Embedding")

    st.divider()

    st.subheader("📄 PDF")

    st.write(st.session_state.current_pdf or "No PDF Uploaded")

    st.write(f"📑 Pages : {st.session_state.page_count}")

    st.write(f"✂️ Chunks : {st.session_state.chunk_count}")

    st.write(f"💬 Messages : {len(st.session_state.messages)}")

    st.divider()

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

if uploaded_file is not None:

    # Process only if a NEW PDF is uploaded
    if st.session_state.current_pdf != uploaded_file.name:

        with st.spinner("Processing PDF..."):

            documents = load_pdf(uploaded_file)

            chunks = split_documents(documents)

            vector_db = create_vector_store(chunks)

            st.session_state.qa_chain = create_rag_chain(vector_db, st.session_state.provider)
            st.session_state.page_count = len(documents)
            st.session_state.chunk_count = len(chunks)

        st.session_state.current_pdf = uploaded_file.name

        # Clear old chat when new PDF is uploaded
        # st.session_state.messages = []
        st.session_state.first_question_asked = False

        st.success("PDF processed successfully!")

# ----------------------------
# Display Chat
# ----------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ----------------------------
# Chat Input
# ----------------------------


if st.session_state.qa_chain:

    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                retriever = st.session_state.qa_chain["retriever"]
                chain = st.session_state.qa_chain["chain"]
 
                docs = retriever.invoke(question)

                context = "\n\n".join(
                    doc.page_content
                    for doc in docs
                )
                
                source_pages = sorted(
                    set(
                        doc.metadata.get("page", 0) + 1
                        for doc in docs
                    )
                )
                

                history = ""

                for message in st.session_state.messages[-10:]:
                    role = "User" if message["role"] == "user" else "Assistant"
                    history += f"{role}: {message['content']}\n"

                answer = chain.invoke(
                    {
                        "history": history,
                        "context": context,
                        "question": question,
                    }
                )
                placeholder = st.empty()
                stream_text = ""

                for word in answer.split():
                    stream_text += word + " "
                    placeholder.markdown(stream_text + "▌")
                    time.sleep(0.02)
                placeholder.markdown(stream_text)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": stream_text
                    }   
                )    
                
                if source_pages:

                    with st.expander("📄 Source Pages", expanded=False):

                        for page in source_pages:
                            st.markdown(f"- Page {page}")