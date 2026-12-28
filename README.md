# Enterprise RAG Assistant

Live demo (Streamlit Community Cloud): https://enterprise-rag-assistant-system.streamlit.app/

Without a `GEMINI_API_KEY` it shows the matching handbook passages instead of a written answer.

A small RAG assistant that answers questions about HR policy documents. It reads a folder of PDFs and text files, builds a local search index, and answers questions with citations to the exact source page.

This started as a way to actually use the HR policy handbook sitting in our shared drive. Nobody reads a 40 page PDF cover to cover. Everyone just searches for the leave policy, the notice period, or the work from home rules. I wanted a chat interface that tells you the rule and shows you the page it came from, so you can verify it yourself.

The project is deliberately small. There is no API server, no database, no docker compose. It is a Streamlit app, a vector index on disk, and a handful of Python modules. That keeps it easy to run on a laptop and easy to understand.

## How it works

The pipeline has three stages.

1. Load and chunk. Every PDF, text file, and markdown file in `data/documents` is loaded and split into chunks of about 500 characters with 100 characters of overlap. The overlap keeps related sentences together across chunk boundaries.
2. Embed and store. Each chunk is turned into a vector using a local sentence transformer model (`all-MiniLM-L6-v2`). The vectors go into a FAISS index, which is saved under `vectorstore/faiss_index`.
3. Retrieve and answer. When you ask a question, the app finds the four closest chunks, builds a prompt with just those chunks, and asks Google Gemini (`gemini-flash-latest`, or set `GEMINI_MODEL`) to answer using only that context. The response shows which pages were used.

The model is told to answer only from the context. If the answer is not in the handbook, it says so instead of guessing.

## Why these choices

I used FAISS because it is fast, free, and keeps everything local. The handbook is small, a few hundred chunks at most, so an in-memory index is plenty. There is no need to pay for a hosted vector database.

I used a simple recursive character splitter instead of a semantic chunker. Semantic chunking needs extra model calls and is overkill for a policy handbook, where each paragraph is usually one self-contained rule. Fixed size chunks with overlap are predictable, cheap, and easy to reason about.

I used a local embedding model because it runs on CPU, needs no API key, and produces good enough vectors for this kind of document. The tradeoff is that a local model has a smaller vocabulary, so unusual acronyms can be missed. So far it gets the handbook questions right.

Gemini Flash is cheap and fast, which is what a chat interface wants. The downside is that it needs an API key and a network call, so the app cannot answer questions fully offline. Retrieval works without a key, but generation does not.

## Project layout

```text
enterprise-rag-assistant/
├── app.py                  # Streamlit web app
├── requirements.txt
├── src/
│   ├── chunking.py         # Load documents and split them into chunks
│   ├── embeddings.py       # Sentence transformer model
│   ├── retriever.py        # FAISS index build, load, and search
│   ├── rag_pipeline.py     # Gemini answer generation with retries
│   └── evaluation.py       # Run a small QA evaluation set
├── data/documents/         # Source PDFs and text files
├── vectorstore/faiss_index/ # The built FAISS index
└── notebooks/              # Exploration notebooks (work in progress)
```

## Running it

You need Python 3.11 or newer. I develop with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Next, add your Gemini API key. Copy the `.env.example` file to `.env` and fill in the key.

```bash
cp .env.example .env
```

Then start the app.

```bash
streamlit run app.py
```

The sidebar shows the documents in `data/documents` and lets you upload new ones. The first time you run the app, click Rebuild Vector Index to build `vectorstore/faiss_index` from the bundled `HR_Policy_Handbook.pdf`. After that, ask a question, for example "how many leave days do employees get?".

### Building the index from the command line

You can also build the index without the UI.

```bash
python -c "from src.retriever import create_and_save_vector_store; from src.embeddings import get_embedding_model; from src.chunking import load_and_split_documents; create_and_save_vector_store(load_and_split_documents(), get_embedding_model())"
```

## Evaluating retrieval quality

There is a small evaluation script with three questions from the handbook. It checks whether the right source shows up in the top results and whether the generated answer contains expected keywords. Answer quality needs `GEMINI_API_KEY`; retrieval quality does not.

```bash
python -m src.evaluation
```

## Known limitations

The index is local to the machine that built it. If you move the repo to another computer, rebuild the index there. The bundled index is a convenience, not a source of truth.

The app has no authentication. Anyone who can reach it can read the documents and use your Gemini quota. Run it only on a machine you trust.

The embedding model downloads itself on first use. You need internet access once when building the index.

The evaluation set is tiny, three questions. It catches big regressions, not subtle ones.

## What I would change next

Add hybrid search. A BM25 keyword retriever combined with the vector search would catch exact phrase matches that embeddings can miss, for example a specific clause number. I left it out to keep the first version simple, but it is the natural next step.

Persist the chunk list next to the index so the app can show which chunk a page came from without searching again.

Replace the hand written evaluation set with a proper golden set, and track retrieval and answer metrics over time.

Add a simple script that rebuilds the index and runs the evaluation in one command, so the setup is reproducible from a fresh clone.

Make the app configurable for the document folder and model name via environment variables instead of constants.
