from pathlib import Path

from langchain_community.vectorstores import FAISS

DEFAULT_INDEX_PATH = "vectorstore/faiss_index"


def create_and_save_vector_store(
    chunked_documents,
    embedding_model,
    save_path: str = DEFAULT_INDEX_PATH,
):
    """Build a FAISS index from chunks and persist it to disk."""
    if not chunked_documents:
        raise ValueError("Refusing to index an empty chunk list.")

    index_dir = Path(save_path)
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    vectorstore = FAISS.from_documents(chunked_documents, embedding_model)
    vectorstore.save_local(str(save_path))
    return vectorstore


def load_vector_store(embedding_model, save_path: str = DEFAULT_INDEX_PATH):
    """Load a previously saved FAISS index, raising if it is missing."""
    if not Path(save_path).exists():
        raise FileNotFoundError(
            f"No FAISS index found at {save_path}. "
            "Build one first with create_and_save_vector_store."
        )
    return FAISS.load_local(save_path, embedding_model, allow_dangerous_deserialization=True)


def retrieve_relevant_chunks(vectorstore, query: str, top_k: int = 4):
    """Return the top_k chunks nearest to query, each paired with a distance score."""
    if not query.strip():
        raise ValueError("query must not be empty.")
    return vectorstore.similarity_search_with_score(query, k=top_k)
