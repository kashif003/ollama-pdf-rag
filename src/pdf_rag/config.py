"""Project settings. Every value can be overridden with an environment variable."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("PDF_RAG_DATA_DIR", PROJECT_ROOT / "data"))
INDEX_DIR = DATA_DIR / "index"
INDEX_PATH = INDEX_DIR / "chunks.index"
METADATA_PATH = INDEX_DIR / "chunk_metadata.pkl"
LIBRARY_DIR = DATA_DIR / "library"
DEFAULT_PDF = DATA_DIR / "raw" / "time_machine.pdf"

EMBED_MODEL = os.getenv("PDF_RAG_EMBED_MODEL", "nomic-embed-text:latest")
CHAT_MODEL = os.getenv("PDF_RAG_CHAT_MODEL", "smollm:latest")

# Longer pages are split into chunks of at most this many words.
CHUNK_WORDS = int(os.getenv("PDF_RAG_CHUNK_WORDS", "300"))

# The included index has one chunk per page and smollm only has a 2048-token
# context, so more than two chunks risks the prompt being truncated.
TOP_K = int(os.getenv("PDF_RAG_TOP_K", "2"))
