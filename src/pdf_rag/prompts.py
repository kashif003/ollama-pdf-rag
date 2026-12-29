"""Prompt text sent to the chat model."""

SYSTEM_PROMPT = (
    "You are a helpful RAG assistant. Answer the question briefly, using only "
    "the provided context. If the answer is not in the context, say you don't "
    "know. Mention the page number the answer comes from."
)


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Page {chunk['page_number']}]\n{' '.join(chunk['sentences'])}"
        for chunk in chunks
    )
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
