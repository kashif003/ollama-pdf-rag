# Streamlit chat frontend. Run with: streamlit run app/streamlit_app.py
import ollama
import streamlit as st

from pdf_rag.config import CHAT_MODEL, EMBED_MODEL
from pdf_rag.generation import stream_answer
from pdf_rag.indexing import load_index
from pdf_rag.retrieval import retrieve

st.set_page_config(page_title="PDF Q&A", page_icon="📄")
st.title("📄 Ask the PDF")
st.caption("Ask questions about the indexed document. Everything runs locally with Ollama.")

get_index = st.cache_resource(load_index)


def show_sources(sources):
    pages = ", ".join(str(chunk["page_number"]) for chunk in sources)
    with st.expander(f"Sources: pages {pages}"):
        for chunk in sources:
            st.markdown(f"**Page {chunk['page_number']}**")
            st.text(" ".join(chunk["sentences"]))


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.write(f"Chat model: `{CHAT_MODEL}`")
    st.write(f"Embedding model: `{EMBED_MODEL}`")
    if st.button("Clear chat"):
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

if query := st.chat_input("Ask a question about the document"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the document..."):
                index, chunks = get_index()
                sources = retrieve(query, index, chunks)
            answer = st.write_stream(stream_answer(query, sources))
        except ConnectionError:
            st.error("Can't reach Ollama. Start it with `ollama serve` and try again.")
        except ollama.ResponseError as e:
            st.error(
                f"Ollama error: {e.error}\n\nIf a model is missing, run "
                f"`ollama pull {EMBED_MODEL}` and `ollama pull {CHAT_MODEL}`."
            )
        else:
            show_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
