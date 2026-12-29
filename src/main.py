import faiss
import ollama
import numpy as np

import pickle

index = faiss.read_index("../embeddings/chunks.index")

with open("../embeddings/chunk_metadata.pkl", "rb") as f:
    chunks = pickle.load(f)

query = "When the Time Traveller first arrives in the year 802,701, what aspect of the Eloi most strongly challenges his initial expectations about human progress?"
query_embedding = ollama.embed(
    model = "nomic-embed-text:latest",
    input = [f"search_query: {query}"]
)["embeddings"]

query_vector = np.array(query_embedding, dtype = "float32")

distance, indicies = index.search(query_vector, k=3)

retrieved_chunks = [chunks[i] for i in indicies[0]]

from utils import prompt

question = prompt(query, retrieved_chunks[0])
print("Question:", query)
print("Generating response..........")
response =ollama.chat(
    model = "smollm:latest ",
    messages= [
        {"role": "system", "content":"you are  are a helpful RAG assistant."
        " Answer question briefly!, you must answer question only form the provided context. "
        "if the context is absent dont answer the question tell I dont know,"
        " Answer question briefly, also tell on which page number the answer is from the context" },
        {"role": "user", "content": question}
    ]
)

answer = response["message"]["content"]

print("answer:", answer)

