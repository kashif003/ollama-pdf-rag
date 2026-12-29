def prompt(question, retrieved_chunks):
    context = "\n\n".join(
        f"[Page {chunk['page_number']}]\n{' '.join(chunk['sentences'])}"
        for chunk in retrieved_chunks
    )

    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
