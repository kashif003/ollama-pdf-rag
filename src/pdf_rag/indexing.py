"""Build, save and load the FAISS index and its chunk metadata."""

import pickle
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import faiss
import numpy as np

from pdf_rag import config
from pdf_rag.embeddings import embed_documents
from pdf_rag.ingestion import load_chunks

# Chunks embedded per request. Small enough for progress to update often.
BATCH_SIZE = 8


def create_index(
    pdf: Path | BinaryIO, on_progress: Callable[[float], None] | None = None
):
    """Index a PDF in memory. Return the FAISS index and its list of chunks.

    on_progress is called with the fraction embedded so far, from 0 to 1.
    """
    chunks = load_chunks(pdf)
    if not chunks:
        raise ValueError("No text found in this PDF. It may be a scan.")

    texts = [" ".join(chunk["sentences"]) for chunk in chunks]
    batches = []
    for start in range(0, len(texts), BATCH_SIZE):
        if on_progress:
            on_progress(start / len(texts))
        batches.append(embed_documents(texts[start : start + BATCH_SIZE]))
    if on_progress:
        on_progress(1.0)

    vectors = np.concatenate(batches)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index, chunks


def build_index(pdf_path: Path = config.DEFAULT_PDF) -> int:
    """Index a PDF and save it, replacing any existing index.

    Return the number of chunks.
    """
    index, chunks = create_index(pdf_path)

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
