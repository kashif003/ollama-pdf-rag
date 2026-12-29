# Streamlit chat frontend. Run with: uv run streamlit run app/streamlit_app.py
from contextlib import closing

import ollama
import streamlit as st
from pypdf.errors import DependencyError, PyPdfError

from pdf_rag import library
from pdf_rag.background import run_in_background
from pdf_rag.config import CHAT_MODEL, EMBED_MODEL
from pdf_rag.generation import stream_answer
from pdf_rag.indexing import create_index, load_index
from pdf_rag.retrieval import retrieve

st.set_page_config(page_title="PDF Q&A", page_icon="📄")
st.title("📄 Ask the PDF")

UPLOAD = "upload"
INCLUDED = "included"

get_included_index = st.cache_resource(load_index)
get_saved_index = st.cache_resource(library.load_document)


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


def show_message(message):
    st.markdown(message["content"])
    if message.get("stopped"):
        st.caption("Response stopped.")
    if message["content"] and message.get("sources"):
        show_sources(message["sources"])


def find_answer(query, index, chunks):
    """Yield the source chunks, then the answer piece by piece."""
    sources = retrieve(query, index, chunks)
    yield sources
    yield from stream_answer(query, sources)


def write_answer(query, index, chunks):
    """Write the answer to the page as it arrives, with a button to stop it."""
    # Clicking Stop makes Streamlit abandon this run and start a new one. The
    # message is stored first, and counts as stopped until it is complete, so
    # that the new run shows whatever had been written.
    message = {"role": "assistant", "content": "", "stopped": True}
    st.session_state.messages.append(message)

    answer_area = st.empty()
    stop_area = st.empty()
    stop_area.button("Stop", icon=":material/stop_circle:")

    with closing(run_in_background(find_answer(query, index, chunks))) as events:
        with answer_area.container(), st.spinner("Thinking...", show_time=True):
            tick = st.empty()
            for event in events:
                tick.empty()  # Streamlit only notices a click when it is called.
                if isinstance(event, list):
                    message["sources"] = event
                elif event:
                    message["content"] = event
                    break
        for event in events:
            message["content"] += event or ""
            answer_area.markdown(message["content"] + " ▌")

    message["stopped"] = False
    stop_area.empty()
    with answer_area.container():
        show_message(message)


def describe_choice(choice):
    if choice == UPLOAD:
        return "Upload a new PDF"
    if choice == INCLUDED:
        return "Included document"
    details = saved_documents[choice]
    return f"{details['name']} ({details['saved_at'][:10]})"


def show_progress(fraction):
    """Draw the embedding progress in the sidebar, with the percentage beside it."""
    with progress_area.container():
        st.write("Embedding PDF")
        bar_column, percent_column = st.columns([3, 1], vertical_alignment="center")
        bar_column.progress(fraction)
        percent_column.write(f"{fraction:.0%}")


def get_uploaded_document(upload):
    """Embed an uploaded PDF once, or reuse its saved embeddings."""
    key = library.document_key(upload.getvalue())
    if library.is_saved(key):
        return key, *get_saved_index(key)
    if st.session_state.get("uploaded_key") != key:
        with st.spinner(f"Reading {upload.name}... Large PDFs can take a while."):
            st.session_state.uploaded_index = create_index(upload, show_progress)
        progress_area.empty()
        st.session_state.uploaded_key = key
    return key, *st.session_state.uploaded_index


def save_upload(key, name, index, chunks):
    library.save_document(key, name, index, chunks)
    st.session_state.choice = key
    st.toast(f"Saved {name}. Pick it from the Document list next time.")


def skip_saving(file_id):
    st.session_state.skipped_file = file_id


def delete_saved(key):
    library.delete_document(key)
    get_saved_index.clear(key)
    st.session_state.choice = UPLOAD


saved_documents = library.list_documents()

with st.sidebar:
    choice = st.selectbox(
        "Document",
        [UPLOAD, *saved_documents, INCLUDED],
        format_func=describe_choice,
        key="choice",
    )
    upload = st.file_uploader("Upload a PDF", type="pdf") if choice == UPLOAD else None
    progress_area = st.empty()
    if choice in saved_documents:
        with st.popover("Delete saved embeddings"):
            st.write(f"Delete the saved embeddings for {saved_documents[choice]['name']}?")
            st.button("Delete", on_click=delete_saved, args=(choice,))
    st.write(f"Chat model: `{CHAT_MODEL}`")
    st.write(f"Embedding model: `{EMBED_MODEL}`")
    clear_chat = st.button("Clear chat")

if choice == UPLOAD and not upload:
    st.info("Upload a PDF in the sidebar, or choose a document from the list there.")
    st.stop()

try:
    if choice == INCLUDED:
        document_id, document_name = INCLUDED, "the included document"
        index, chunks = get_included_index()
    elif choice == UPLOAD:
        document_name = f"**{upload.name}**"
        document_id, index, chunks = get_uploaded_document(upload)
    else:
        document_id, document_name = choice, f"**{saved_documents[choice]['name']}**"
        index, chunks = get_saved_index(choice)
except (ConnectionError, ollama.ResponseError) as e:
    show_ollama_error(e)
    st.stop()
except (PyPdfError, DependencyError, ValueError) as e:
    st.error(f"Can't read this PDF: {e}")
    st.stop()

st.caption(f"Answering from {document_name}. Everything runs locally with Ollama.")

# Start a new chat when the document changes, so answers never mix documents.
if clear_chat or st.session_state.get("document_id") != document_id:
    st.session_state.messages = []
    st.session_state.document_id = document_id

if upload and library.is_saved(document_id):
    st.success("This PDF was already saved, so its saved embeddings are being used.")
elif upload and st.session_state.get("skipped_file") != upload.file_id:
    with st.container(border=True):
        st.write(
            f"**Save the embeddings for {upload.name} on this computer?** "
            "Next time you can use it without uploading or embedding it again."
        )
        save_column, skip_column = st.columns(2)
        save_column.button(
            "Save embeddings",
            type="primary",
            width="stretch",
            on_click=save_upload,
            args=(document_id, upload.name, index, chunks),
        )
        skip_column.button(
            "Not now", width="stretch", on_click=skip_saving, args=(upload.file_id,)
        )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        show_message(message)

if query := st.chat_input("Ask a question about the document"):
    question = {"role": "user", "content": query}
    st.session_state.messages.append(question)
    with st.chat_message("user"):
        show_message(question)

    with st.chat_message("assistant"):
        try:
            write_answer(query, index, chunks)
        except (ConnectionError, ollama.ResponseError) as e:
            st.session_state.messages.pop()
            show_ollama_error(e)
