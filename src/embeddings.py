from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME):
    """Return the sentence transformer used for both indexing and querying.

    The same model must be used at index time and query time, or the vector
    space will not line up.
    """
    try:
        return HuggingFaceEmbeddings(model_name=model_name)
    except Exception as exc:
        raise RuntimeError(f"Could not load embedding model {model_name!r}.") from exc
