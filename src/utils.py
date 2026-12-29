def prompt(question, retrieved_chunks):
    context = "/n/n".join(
        [f"[Source {i+1} {chunk} " for i, chunk in enumerate(retrieved_chunks)]
    )

    prompt = f"""
            context:
            {context}

            Question: {question}

            Answer:

            """
    return prompt