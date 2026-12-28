import os
import time

import google.generativeai as genai

# gemini-1.5-flash was retired, so use the moving alias and allow an override.
DEFAULT_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
DEFAULT_MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 2


def generate_rag_answer(
    query: str,
    retrieved_docs_with_scores: list,
    model_name: str = DEFAULT_MODEL_NAME,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict:
    """Ground an answer in the retrieved chunks using Gemini.

    Returns a dict with "answer" and "sources" keys. Without an API key it
    returns the closest passages. When no chunks were retrieved it returns a
    message instead of raising, so the caller can surface it in the UI.
    """
    if not query or not query.strip():
        return {"answer": "Please ask a question first.", "sources": []}

    if not retrieved_docs_with_scores:
        return {
            "answer": "I could not find anything in the handbook that answers this.",
            "sources": [],
        }

    context_blocks, sources = _format_context(retrieved_docs_with_scores)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"answer": _passages_only(retrieved_docs_with_scores), "sources": sources}

    prompt = _build_prompt(query, context_blocks)

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt)
            answer = response.text.strip() if response.text else ""
            if not answer:
                return {"answer": "Gemini returned an empty response.", "sources": sources}
            return {"answer": answer, "sources": sources}
        except Exception as exc:
            if _is_rate_limit(exc) and attempt < max_retries - 1:
                time.sleep(BACKOFF_BASE_SECONDS * (2**attempt))
                continue
            return {"answer": "Could not generate an answer, please try again.", "sources": sources}

    return {"answer": "Could not generate an answer after retries.", "sources": sources}


def _passages_only(retrieved_docs_with_scores: list, limit: int = 2) -> str:
    """Without a key, show the closest handbook passages instead of an error."""
    passages = []
    for item in retrieved_docs_with_scores[:limit]:
        doc = item[0] if isinstance(item, tuple) else item
        page = doc.metadata.get("page", 0) + 1
        passages.append(f"> {' '.join(doc.page_content.split())}\n>\n> Page {page}")
    return (
        "Closest passages in the handbook (no language model is connected, "
        "so this is search only):\n\n" + "\n\n".join(passages)
    )


def _format_context(retrieved_docs_with_scores: list):
    context_blocks = []
    sources = []
    seen = set()
    for item in retrieved_docs_with_scores:
        doc = item[0] if isinstance(item, tuple) else item
        metadata = doc.metadata
        source_name = metadata.get("source", "Unknown document")
        page = metadata.get("page", 0) + 1
        chunk_id = metadata.get("chunk_id", "-")
        label = f"{source_name} (page {page})"
        if label not in seen:
            seen.add(label)
            sources.append(label)
        context_blocks.append(f"[{source_name} | page {page} | chunk {chunk_id}]\n{doc.page_content}")
    return context_blocks, sources


def _build_prompt(query: str, context_blocks: list) -> str:
    combined_context = "\n\n---\n\n".join(context_blocks)
    return (
        "You answer questions about an HR policy handbook. Answer using only the "
        "context below. If the context does not contain the answer, say so and "
        "do not guess.\n\n"
        f"Context:\n{combined_context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def _is_rate_limit(exc: Exception) -> bool:
    message = str(exc).lower()
    return "429" in message or "resourceexhausted" in message
