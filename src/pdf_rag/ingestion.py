"""Read a PDF and turn it into clean, page-numbered chunks."""

import re
from pathlib import Path

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from pypdf import PdfReader


def read_pages(pdf_path: Path) -> list[str]:
    """Return the raw text of each page."""
    return [page.extract_text() for page in PdfReader(pdf_path).pages]


def clean_text(text: str) -> str:
    """Drop punctuation other than full stops and normalise whitespace."""
    words = (re.sub(r"[^\w\s.]", "", word) for word in word_tokenize(text))
    return " ".join(word for word in words if word)


def chunk_pages(pages: list[str]) -> list[dict]:
    """Make one chunk per page, skipping pages without text."""
    # TODO: split long pages into smaller, token-based chunks.
    chunks = []
    for page_number, page in enumerate(pages, start=1):
        sentences = sent_tokenize(clean_text(page))
        if sentences:
            chunks.append({"sentences": sentences, "page_number": page_number})
    return chunks


def load_chunks(pdf_path: Path) -> list[dict]:
    """Read, clean and chunk a PDF."""
    # NLTK 3.9+ uses "punkt_tab"; older versions use "punkt".
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    return chunk_pages(read_pages(pdf_path))
