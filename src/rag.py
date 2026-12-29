# Shared RAG logic used by both the CLI (main.py) and the web app (app.py).
import pickle
from pathlib import Path

import faiss
import numpy as np
import ollama

from utils import prompt

EMBEDDINGS_DIR = Path(__file__).resolve().parent.parent / "embeddings"
EMBED_MODEL = "nomic-embed-text:latest"
CHAT_MODEL = "smollm:latest"
# Each chunk is a whole PDF page and smollm only has a 2048-token context,
# so more than two pages risks the prompt being truncated.
TOP_K = 2

SYSTEM_PROMPT = (
    "You are a helpful RAG assistant. Answer the question briefly, using only "
    "the provided context. If the answer is not in the context, say you don't "
    "know. Mention the page number the answer comes from."
)


def load_index():
    """Return the FAISS index and its matching list of chunks."""
    index = faiss.read_index(str(EMBEDDINGS_DIR / "chunks.index"))
    with open(EMBEDDINGS_DIR / "chunk_metadata.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def retrieve(query, index, chunks, k=TOP_K):
    """Return the k chunks closest to the query."""
    embedding = ollama.embed(
        model=EMBED_MODEL,
        input=[f"search_query: {query}"],
    )["embeddings"]
    _, indices = index.search(np.array(embedding, dtype="float32"), k=k)
    # FAISS pads with -1 when it finds fewer than k results.
    return [chunks[i] for i in indices[0] if i >= 0]


def stream_answer(query, retrieved_chunks):
    """Yield the answer piece by piece as the model generates it."""
    stream = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt(query, retrieved_chunks)},
        ],
        stream=True,
    )
    for part in stream:
        yield part["message"]["content"]
