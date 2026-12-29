"""Generate answers with the Ollama chat model."""

from collections.abc import Iterator
from contextlib import closing

import ollama

from pdf_rag import config
from pdf_rag.prompts import SYSTEM_PROMPT, build_prompt


def stream_answer(question: str, chunks: list[dict]) -> Iterator[str]:
    """Yield the answer piece by piece as the model generates it."""
    stream = ollama.chat(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
        stream=True,
    )
    # Closing the stream early makes Ollama stop generating.
    with closing(stream):
        for part in stream:
            yield part["message"]["content"]
