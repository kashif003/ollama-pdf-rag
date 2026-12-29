from rag import load_index, retrieve, stream_answer

query = "When the Time Traveller first arrives in the year 802,701, what aspect of the Eloi most strongly challenges his initial expectations about human progress?"

index, chunks = load_index()
retrieved_chunks = retrieve(query, index, chunks)

print("Question:", query)
print("Generating response..........")
print("answer: ", end="")
for piece in stream_answer(query, retrieved_chunks):
    print(piece, end="", flush=True)
print()
