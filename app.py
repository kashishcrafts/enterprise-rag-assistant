import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from glass_theme import apply_theme
from src.chunking import load_and_split_documents
from src.embeddings import get_embedding_model
from src.retriever import (
    DEFAULT_INDEX_PATH,
    create_and_save_vector_store,
    load_vector_store,
    retrieve_relevant_chunks,
)
from src.rag_pipeline import generate_rag_answer

load_dotenv()

DOCUMENTS_DIR = Path("data/documents")
INDEX_PATH = Path(DEFAULT_INDEX_PATH)

st.set_page_config(
    page_title="Enterprise RAG Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown("### Handbook settings")
    st.markdown("---")

    st.markdown("#### Document Repository")
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    uploaded_file = st.file_uploader("Upload PDF or text document", type=["pdf", "txt", "md"])
    if uploaded_file is not None:
        file_path = DOCUMENTS_DIR / uploaded_file.name
        if not file_path.exists():
            file_path.write_bytes(uploaded_file.getbuffer())
            st.success(f"Uploaded: {uploaded_file.name}")
            st.rerun()

    files = sorted(p.name for p in DOCUMENTS_DIR.iterdir() if p.is_file())
    if files:
        st.markdown("**Active knowledge base files:**")
        for name in files:
            st.markdown(f"`{name}`")
    else:
        st.info("No documents uploaded yet.")

    st.markdown("---")

    if st.button("Rebuild Vector Index", type="primary", use_container_width=True):
        with st.spinner("Processing documents and building embeddings..."):
            try:
                chunks = load_and_split_documents(data_dir=str(DOCUMENTS_DIR))
                if not chunks:
                    st.warning("No supported documents found. Add PDFs or text files first.")
                else:
                    emb_model = get_embedding_model()
                    create_and_save_vector_store(chunks, emb_model)
                    st.success(f"Indexed {len(chunks)} chunks.")
            except Exception as exc:
                st.error(f"Index build failed: {exc}")

    st.markdown("---")
    st.markdown("#### Status")

    api_key_ok = bool(os.getenv("GEMINI_API_KEY"))
    st.markdown(f"**Gemini API:** {'connected' if api_key_ok else 'off, search only'}")

    db_ok = INDEX_PATH.exists()
    st.markdown(f"**Vector store:** {'ready' if db_ok else 'not found'}")

st.title("Ask the handbook")
st.markdown(
    '<p class="lede">Answers from an HR policy document, with the page they came from. '
    "Try: how many leave days do employees get?</p>",
    unsafe_allow_html=True,
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Verified source citations"):
                for source in message["sources"]:
                    st.markdown(f'<div class="source-card">{source}</div>', unsafe_allow_html=True)

if user_query := st.chat_input("Ask a question about the handbook..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook and generating a response..."):
            if not INDEX_PATH.exists():
                response_data = {
                    "answer": "The vector index is missing. Upload documents in the sidebar and click Rebuild Vector Index first.",
                    "sources": [],
                }
            else:
                try:
                    emb_model = get_embedding_model()
                    vectorstore = load_vector_store(emb_model)
                    retrieved_docs = retrieve_relevant_chunks(vectorstore, user_query, top_k=4)
                    response_data = generate_rag_answer(user_query, retrieved_docs)
                except Exception as exc:
                    response_data = {"answer": f"Something went wrong: {exc}", "sources": []}

        st.markdown(response_data["answer"])
        if response_data["sources"]:
            with st.expander("Verified source citations"):
                for source in response_data["sources"]:
                    st.markdown(f'<div class="source-card">{source}</div>', unsafe_allow_html=True)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response_data["answer"],
                "sources": response_data["sources"],
            }
        )
