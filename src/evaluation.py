from src.embeddings import get_embedding_model
from src.retriever import DEFAULT_INDEX_PATH, load_vector_store, retrieve_relevant_chunks
from src.rag_pipeline import generate_rag_answer

EVAL_DATASET = [
    {
        "query": "What is the policy for working from home?",
        "expected_keywords": ["remote work", "remote work days", "manager"],
        "expected_source": "HR_Policy_Handbook.pdf",
    },
    {
        "query": "What is the notice period for resignation?",
        "expected_keywords": ["notice period", "probationary"],
        "expected_source": "HR_Policy_Handbook.pdf",
    },
    {
        "query": "How many annual leave days do employees get?",
        "expected_keywords": ["leave", "days"],
        "expected_source": "HR_Policy_Handbook.pdf",
    },
]


def run_evaluation(index_path: str = DEFAULT_INDEX_PATH):
    """Run the evaluation dataset against the local index and report retrieval
    and answer quality. Retrieval works offline; answer generation needs GEMINI_API_KEY.
    """
    try:
        vectorstore = load_vector_store(get_embedding_model(), index_path)
    except FileNotFoundError as exc:
        print(f"Evaluation aborted: {exc}")
        return

    total_tests = len(EVAL_DATASET)
    retrieval_passed = 0
    answer_passed = 0

    print(f"Running {total_tests} evaluation cases...")
    print("=" * 60)

    for idx, test in enumerate(EVAL_DATASET, 1):
        query = test["query"]
        print(f"\n[Test {idx}/{total_tests}] Query: {query!r}")

        retrieved = retrieve_relevant_chunks(vectorstore, query, top_k=3)

        source_matched = any(
            test["expected_source"] in doc.metadata.get("source", "")
            for doc, _score in retrieved
        )
        if source_matched:
            retrieval_passed += 1
            print("  Retrieval check: PASSED (found expected source)")
        else:
            print("  Retrieval check: FAILED (expected source not in top-k chunks)")
            for doc, score in retrieved:
                print(f"    - {doc.metadata.get('source')} (score {score:.2f})")

        result = generate_rag_answer(query, retrieved)
        answer_text = result["answer"].lower()
        keywords_found = all(kw.lower() in answer_text for kw in test["expected_keywords"])
        if keywords_found:
            answer_passed += 1
            print("  Answer quality check: PASSED (expected keywords found)")
        else:
            print("  Answer quality check: FAILED (keywords missing)")
            print(f"    Answer: {result['answer'][:160]}...")

    print("\n" + "=" * 60)
    print(f"Retrieval accuracy: {retrieval_passed}/{total_tests}")
    print(f"Answer correctness: {answer_passed}/{total_tests}")
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()
