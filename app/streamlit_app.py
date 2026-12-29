# Streamlit chat frontend. Run with: uv run streamlit run app/streamlit_app.py
import ollama
import streamlit as st
from pypdf.errors import DependencyError, PyPdfError

from pdf_rag.config import CHAT_MODEL, EMBED_MODEL
from pdf_rag.generation import stream_answer
from pdf_rag.indexing import create_index, load_index
from pdf_rag.retrieval import retrieve

st.set_page_config(page_title="PDF Q&A", page_icon="📄")
st.title("📄 Ask the PDF")

get_default_index = st.cache_resource(load_index)


def show_ollama_error(error):
    if isinstance(error, ConnectionError):
        st.error("Can't reach Ollama. Start it with `ollama serve` and try again.")
    else:
        st.error(
            f"Ollama error: {error.error}\n\nIf a model is missing, run "
            f"`ollama pull {EMBED_MODEL}` and `ollama pull {CHAT_MODEL}`."
        )


def show_sources(sources):
    # Two chunks can come from the same page, so list each page once.
    pages = ", ".join(dict.fromkeys(str(chunk["page_number"]) for chunk in sources))
    with st.expander(f"Sources: pages {pages}"):
        for chunk in sources:
            st.markdown(f"**Page {chunk['page_number']}**")
            st.text(" ".join(chunk["sentences"]))


def get_uploaded_index(upload):
    """Index an uploaded PDF once and keep it for this browser session."""
    if st.session_state.get("indexed_file") != upload.file_id:
        with st.spinner(f"Reading {upload.name}... Large PDFs can take a while."):
            st.session_state.uploaded_index = create_index(upload)
        st.session_state.indexed_file = upload.file_id
    return st.session_state.uploaded_index


with st.sidebar:
    upload = st.file_uploader("Upload a PDF", type="pdf")
    st.write(f"Chat model: `{CHAT_MODEL}`")
    st.write(f"Embedding model: `{EMBED_MODEL}`")
    clear_chat = st.button("Clear chat")

# Start a new chat when the document changes, so answers never mix documents.
document_id = upload.file_id if upload else None
if (
    clear_chat
    or "messages" not in st.session_state
    or st.session_state.document_id != document_id
):
    st.session_state.messages = []
    st.session_state.document_id = document_id

document_name = f"**{upload.name}**" if upload else "the included document"
st.caption(f"Answering from {document_name}. Everything runs locally with Ollama.")

try:
    index, chunks = get_uploaded_index(upload) if upload else get_default_index()
except (ConnectionError, ollama.ResponseError) as e:
    show_ollama_error(e)
    st.stop()
except (PyPdfError, DependencyError, ValueError) as e:
    st.error(f"Can't read this PDF: {e}")
    st.stop()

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
                sources = retrieve(query, index, chunks)
            answer = st.write_stream(stream_answer(query, sources))
        except (ConnectionError, ollama.ResponseError) as e:
            show_ollama_error(e)
        else:
            show_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
