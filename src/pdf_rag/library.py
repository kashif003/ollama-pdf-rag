"""Save embedded PDFs on disk so they can be reused without embedding again.

Each saved PDF is a folder in config.LIBRARY_DIR holding its FAISS index, its
chunks and some details about it. The PDF itself is not stored.
"""

import hashlib
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import faiss

from pdf_rag import config


def document_key(pdf_bytes: bytes) -> str:
    """Identify a PDF by its content and the settings used to embed it."""
    settings = f"{config.EMBED_MODEL}|{config.CHUNK_WORDS}|".encode()
    return hashlib.sha256(settings + pdf_bytes).hexdigest()[:32]


def save_document(key: str, name: str, index, chunks: list[dict]) -> None:
    """Save an embedded PDF. Does nothing if it is already saved."""
    if is_saved(key):
        return
    config.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    # Write to a temporary folder first so a crash can't leave a half-saved PDF.
    with tempfile.TemporaryDirectory(dir=config.LIBRARY_DIR, prefix=".") as temp:
        folder = Path(temp) / key
        folder.mkdir()
        faiss.write_index(index, str(folder / "chunks.index"))
        (folder / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
        details = {
            "name": name,
            "embed_model": config.EMBED_MODEL,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        (folder / "details.json").write_text(json.dumps(details), encoding="utf-8")
        folder.rename(config.LIBRARY_DIR / key)


def is_saved(key: str) -> bool:
    return (config.LIBRARY_DIR / key / "details.json").is_file()


def list_documents() -> dict[str, dict]:
    """Return the details of each usable saved PDF by key, newest first.

    PDFs embedded with a different model are left out, because their vectors
    can't be compared with the current model's.
    """
    documents = {}
    for path in config.LIBRARY_DIR.glob("[!.]*/details.json"):
        details = json.loads(path.read_text(encoding="utf-8"))
        if details["embed_model"] == config.EMBED_MODEL:
            documents[path.parent.name] = details
    return dict(
        sorted(documents.items(), key=lambda item: item[1]["saved_at"], reverse=True)
    )


def load_document(key: str):
    """Return a saved PDF's FAISS index and list of chunks."""
    folder = config.LIBRARY_DIR / key
    index = faiss.read_index(str(folder / "chunks.index"))
    chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
    return index, chunks


def delete_document(key: str) -> None:
    shutil.rmtree(config.LIBRARY_DIR / key)
