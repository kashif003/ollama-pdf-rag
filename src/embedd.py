# This file will be used to make the embeddings from the text.

import ollama
import faiss
import numpy as np
import pickle
import tqdm

from inject import Injector

injector = Injector("time_machine.pdf")

chunks = injector.chunks
texts = [f"search_document: {c['sentences']}" for c in chunks]

response = ollama.embed(
    model="nomic-embed-text:latest",
    input=texts
)

embeddings = np.array(response["embeddings"], dtype="float32")
dimension = embeddings.shape[1]
print("[INFO] Embedding shape:", embeddings.shape)

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
with open("chunk_metadata.pkl", "wb") as f:
    pickle.dump(chunks, f)

faiss.write_index(index, "chunks.index")