# Ollama PDF RAG

Ask questions about a PDF, entirely offline. A small **local-first Retrieval-Augmented Generation (RAG) pipeline** that uses [Ollama](https://ollama.com) for embeddings and chat, and FAISS for search.

## How it works

```
data/raw/*.pdf
   │  ingestion.py    read, clean and chunk the PDF (one chunk per page)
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
│   └── index/               # Generated FAISS index and chunk metadata
├── src/pdf_rag/
│   ├── config.py            # Paths, model names and settings
│   ├── ingestion.py         # PDF → chunks
│   ├── embeddings.py        # Text → vectors
│   ├── indexing.py          # Build, save and load the index
│   ├── retrieval.py         # Question → relevant chunks
│   ├── prompts.py           # Prompt text
│   ├── generation.py        # Chunks → answer
│   └── cli.py               # `pdf-rag` command
├── tests/
├── pyproject.toml           # Dependencies and tool settings
└── requirements.txt         # Installs the project from pyproject.toml
```

## Getting started

Requires Python 3.10+ and [Ollama](https://ollama.com) installed and running. Run everything from the repository root.

```bash
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull smollm
```

Start the web frontend:

```bash
streamlit run app/streamlit_app.py
```

Or ask from the command line:

```bash
pdf-rag ask "Who are the Eloi?"
```

An index for *The Time Machine* is included. To use another PDF, build a new one (this replaces the existing index):

```bash
pdf-rag index path/to/document.pdf
```

## Configuration

Set these environment variables to override the defaults in `config.py`:

| Variable | Default |
| --- | --- |
| `PDF_RAG_DATA_DIR` | `data/` |
| `PDF_RAG_EMBED_MODEL` | `nomic-embed-text:latest` |
| `PDF_RAG_CHAT_MODEL` | `smollm:latest` |
| `PDF_RAG_TOP_K` | `2` |

Rebuild the index after changing the embedding model.

## Development

```bash
pip install -e ".[dev]"
pytest
```
