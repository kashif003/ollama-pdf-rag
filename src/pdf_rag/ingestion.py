"""Read a PDF and turn it into clean, page-numbered chunks."""

import re
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

from pdf_rag import config


def read_pages(pdf: Path | BinaryIO) -> list[str]:
    """Return the raw text of each page."""
    return [page.extract_text() for page in PdfReader(pdf).pages]


def to_sentences(text: str) -> list[str]:
    """Tidy up whitespace and split text into sentences."""
    text = " ".join(text.split())
    return re.split(r"(?<=[.!?])\s+", text) if text else []


def group_sentences(sentences: list[str], max_words: int) -> list[list[str]]:
    """Group sentences so that no group has more than max_words words."""
    groups, current, count = [], [], 0
    for sentence in sentences:
        words = sentence.split()
        # Tables and lists can produce one huge "sentence", so cut those up too.
        for start in range(0, len(words), max_words):
            piece = words[start : start + max_words]
            if current and count + len(piece) > max_words:
                groups.append(current)
                current, count = [], 0
            current.append(" ".join(piece))
            count += len(piece)
    if current:
        groups.append(current)
    return groups


def chunk_pages(pages: list[str], max_words: int = config.CHUNK_WORDS) -> list[dict]:
    """Split pages into chunks that never cross a page, skipping empty pages."""
    return [
        {"sentences": group, "page_number": page_number}
        for page_number, page in enumerate(pages, start=1)
        for group in group_sentences(to_sentences(page), max_words)
    ]


def load_chunks(pdf: Path | BinaryIO) -> list[dict]:
    """Read, clean and chunk a PDF, given as a path or an open file."""
    return chunk_pages(read_pages(pdf))
