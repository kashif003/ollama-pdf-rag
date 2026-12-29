# Ollama PDF RAG

Ask questions about a PDF, entirely offline. A small **local-first Retrieval-Augmented Generation (RAG) pipeline** that uses [Ollama](https://ollama.com) for embeddings and chat, and FAISS for search.

## How it works

```
data/raw/*.pdf
   │  ingestion.py    read, clean and chunk the PDF (up to 300 words each)
   │  embeddings.py   embed each chunk with nomic-embed-text
   │  indexing.py     store the vectors in FAISS
   ▼
data/index/
   │  retrieval.py    embed the question, find the 2 closest chunks
   │  prompts.py      build a prompt from those chunks
   │  generation.py   smollm answers using only that context
   ▼
Answer with source pages (command line or Streamlit)
```

## Project structure

```
├── app/
│   └── streamlit_app.py     # Web frontend
├── data/
│   ├── raw/                 # Source PDFs
│   ├── index/               # Generated FAISS index and chunk metadata
│   └── library/             # Embeddings saved from the web frontend (not in Git)
├── src/pdf_rag/
│   ├── background.py        # Keep the app responsive during slow work
│   ├── config.py            # Paths, model names and settings
│   ├── ingestion.py         # PDF → chunks
│   ├── embeddings.py        # Text → vectors
│   ├── indexing.py          # Build, save and load the index
│   ├── library.py           # Save and reuse embedded PDFs
│   ├── retrieval.py         # Question → relevant chunks
│   ├── prompts.py           # Prompt text
│   ├── generation.py        # Chunks → answer
│   └── cli.py               # `pdf-rag` command
├── tests/
├── pyproject.toml           # Dependencies and tool settings
└── uv.lock                  # Exact dependency versions
```

## Getting started

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com), with Ollama running. uv installs a suitable Python version if you don't have one. Run everything from the repository root.

```bash
uv sync
ollama pull nomic-embed-text
ollama pull smollm
```

Start the web frontend, then upload a PDF in the sidebar or choose the included one:

```bash
uv run streamlit run app/streamlit_app.py
```

Or ask from the command line:

```bash
uv run pdf-rag ask "Who are the Eloi?"
```

After an upload, the app offers to save its embeddings in `data/library/`. Saved PDFs appear in the sidebar's **Document** list, so you can use them again without uploading or embedding them. Only the extracted text and embeddings are saved, not the PDF file.

An index for *The Time Machine* is included. To change the PDF that the command line and the web frontend's included document use, build a new one (this replaces the existing index):

```bash
uv run pdf-rag index path/to/document.pdf
```

## Configuration

Set these environment variables to override the defaults in `config.py`:

| Variable | Default |
| --- | --- |
| `PDF_RAG_DATA_DIR` | `data/` |
| `PDF_RAG_EMBED_MODEL` | `nomic-embed-text:latest` |
| `PDF_RAG_CHAT_MODEL` | `smollm:latest` |
| `PDF_RAG_CHUNK_WORDS` | `300` |
| `PDF_RAG_TOP_K` | `2` |

Rebuild the index after changing the embedding model or chunk size.

## Development

```bash
uv run pytest
uv run ruff check .
```

Add or remove a dependency (this updates `pyproject.toml` and `uv.lock`):

```bash
uv add <package>
uv remove <package>
```
