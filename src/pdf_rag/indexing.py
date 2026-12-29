"""Build, save and load the FAISS index and its chunk metadata."""

import pickle
from pathlib import Path

import faiss

from pdf_rag import config
from pdf_rag.embeddings import embed_documents
from pdf_rag.ingestion import load_chunks


def build_index(pdf_path: Path = config.DEFAULT_PDF) -> int:
    """Index a PDF, replacing any existing index. Return the number of chunks."""
    chunks = load_chunks(pdf_path)
    if not chunks:
        raise ValueError(f"No text found in {pdf_path}")

    vectors = embed_documents([" ".join(chunk["sentences"]) for chunk in chunks])
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.INDEX_PATH))
    with open(config.METADATA_PATH, "wb") as f:
        pickle.dump(chunks, f)
    return len(chunks)


def load_index():
    """Return the FAISS index and its matching list of chunks."""
    index = faiss.read_index(str(config.INDEX_PATH))
    with open(config.METADATA_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks
