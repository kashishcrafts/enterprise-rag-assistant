import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


def load_and_split_documents(
    data_dir: str = "data/documents",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list:
    """Load every supported file in data_dir, then split it into overlapping chunks.

    The splitter tries paragraph boundaries first, then sentences, then spaces,
    and finally raw characters. The overlap keeps a sentence from being cut in
    half at a chunk edge.
    """
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {data_dir}. Point data_dir at a "
            "folder that contains the PDFs or text files to index."
        )

    pages = []
    for file_path in sorted(data_path.iterdir()):
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            pages.extend(_load_file(file_path))
        except Exception as exc:  # one bad file should not stop the rest
            logger.warning("Skipping %s: %s", file_path.name, exc)

    if not pages:
        logger.warning("No supported documents found in %s", data_dir)
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(pages)
    _assign_chunk_ids(chunks)
    logger.info("Split %d page(s) into %d chunks.", len(pages), len(chunks))
    return chunks


def _load_file(file_path: Path) -> list:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    else:
        loader = TextLoader(str(file_path), encoding="utf-8")

    docs = loader.load()
    file_type = "PDF" if suffix == ".pdf" else "Text"
    for doc in docs:
        doc.metadata.update(source=file_path.name, file_type=file_type)
    return docs


def _assign_chunk_ids(chunks: list) -> None:
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk_{idx}"
        chunk.metadata.setdefault("page", 0)
