"""Turn text into vectors with Ollama."""

import numpy as np
import ollama

from pdf_rag import config


def _embed(texts: list[str]) -> np.ndarray:
    response = ollama.embed(model=config.EMBED_MODEL, input=texts)
    return np.array(response["embeddings"], dtype="float32")


# nomic-embed-text expects these prefixes to tell documents and queries apart.
def embed_documents(texts: list[str]) -> np.ndarray:
    return _embed([f"search_document: {text}" for text in texts])


def embed_query(query: str) -> np.ndarray:
    return _embed([f"search_query: {query}"])
