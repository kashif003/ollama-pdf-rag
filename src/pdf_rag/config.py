"""Project settings. Every value can be overridden with an environment variable."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("PDF_RAG_DATA_DIR", PROJECT_ROOT / "data"))
INDEX_DIR = DATA_DIR / "index"
INDEX_PATH = INDEX_DIR / "chunks.index"
METADATA_PATH = INDEX_DIR / "chunk_metadata.pkl"
DEFAULT_PDF = DATA_DIR / "raw" / "time_machine.pdf"

EMBED_MODEL = os.getenv("PDF_RAG_EMBED_MODEL", "nomic-embed-text:latest")
CHAT_MODEL = os.getenv("PDF_RAG_CHAT_MODEL", "smollm:latest")

# Each chunk is a whole PDF page and smollm only has a 2048-token context,
# so more than two pages risks the prompt being truncated.
TOP_K = int(os.getenv("PDF_RAG_TOP_K", "2"))
