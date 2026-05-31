"""
STEP 1 of RAG: turn each PDF into smaller chunks.
"""

from dataclasses import dataclass
from pathlib import Path

import fitz

from .config import CONFIG


@dataclass
class Chunk:
    """One chunk of text from a PDF, along with metadata about where it came from."""

    text: str          # the actual text of the chunk
    arxiv_id: str      # which paper it belongs to, e.g. "2604.21017"
    chunk_index: int   # 0, 1, 2, ... the chunk's position within that paper
    page: int          # which PDF page it came from (used when we cite sources)

    @property
    def id(self) -> str:
        # A unique id for this chunk
        # ChromaDB needs a unique id for every item we store.
        return f"{self.arxiv_id}::{self.chunk_index}"


def clean_text(text: str) -> str:
    """Clean up the raw text extracted from a PDF page and prepare it for chunking."""
    text = text.replace("\x00", "")     # drop stray "null" characters
    text = " ".join(text.split())       # collapse all runs of spaces/newlines into single spaces
    return text.strip()


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split one long string into smaller chunks, with some overlap between them."""
    pieces = []
    start = 0
    step = chunk_size - overlap         # how far the window moves each time

    while start < len(text):
        window = text[start : start + chunk_size]   # take `chunk_size` characters
        if window.strip():                          # ignore empty/blank windows
            pieces.append(window.strip())
        start += step                               # slide the window forward

    return pieces


def chunk_pdf(pdf_path: Path, arxiv_id: str) -> list[Chunk]:
    """Read one PDF and return all of its chunks."""
    chunks = []
    chunk_index = 0

    # fitz.open() opens the PDF. Looping over it gives us one page at a time.
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):   # page_number = 1, 2, 3, ...
            text = clean_text(page.get_text("text"))
            if not text:
                continue  # skip blank pages

            # cut this page's text into overlapping pieces and record each one
            for piece in split_into_chunks(text, CONFIG.chunk_size, CONFIG.chunk_overlap):
                chunks.append(
                    Chunk(
                        text=piece,
                        arxiv_id=arxiv_id,
                        chunk_index=chunk_index,
                        page=page_number,
                    )
                )
                chunk_index += 1

    return chunks
