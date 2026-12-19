import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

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

st.markdown(
    """
<style>
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
        font-family: 'Inter', sans-serif;
    }
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8, #818CF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #94A3B8;
        margin-bottom: 1.5rem;
    }
    section[data-testid="stSidebar"] {
        background-color: #1E293B;
        border-right: 1px solid #334155;
    }
    .source-card {
        background-color: #1E293B;
        border-left: 4px solid #38BDF8;
        padding: 12px 16px;
        margin: 8px 0;
        border-radius: 6px;
        font-size: 0.9rem;
        color: #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .status-active {
        background-color: rgba(16, 185, 129, 0.2);
        color: #34D399;
    }
    .status-inactive {
        background-color: rgba(239, 68, 68, 0.2);
        color: #F87171;
    }
</style>
""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown("### Enterprise AI Control")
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
    st.markdown("#### System telemetry")

    api_key_ok = bool(os.getenv("GEMINI_API_KEY"))
    api_badge = (
        '<span class="status-badge status-active">Connected</span>'
        if api_key_ok
        else '<span class="status-badge status-inactive">Missing key</span>'
    )
    st.markdown(f"**Gemini API:** {api_badge}", unsafe_allow_html=True)

    db_ok = INDEX_PATH.exists()
    db_badge = (
        '<span class="status-badge status-active">Active</span>'
        if db_ok
        else '<span class="status-badge status-inactive">Not found</span>'
    )
    st.markdown(f"**Vector store:** {db_badge}", unsafe_allow_html=True)

st.markdown('<p class="main-title">Enterprise RAG Assistant</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Answers grounded in your HR policy documents.</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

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
