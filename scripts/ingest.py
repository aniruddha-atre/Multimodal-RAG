"""Ingest the downloaded PDFs into ChromaDB: extract -> chunk -> embed -> store.

Usage:
    uv run python scripts/ingest.py            # ingest all papers in data/papers
    uv run python scripts/ingest.py --reset    # wipe the collection first
    uv run python scripts/ingest.py --limit 5  # only the first 5 papers (quick test)
"""

from __future__ import annotations

import argparse
import time

from rag.chunking import chunk_pdf
from rag.config import CONFIG
from rag.index import add_chunks, get_collection


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reset", action="store_true", help="Delete and recreate the collection first.")
    p.add_argument("--limit", type=int, default=None, help="Only ingest the first N PDFs.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    pdfs = sorted(CONFIG.papers_dir.glob("*.pdf"))
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print(f"No PDFs found in {CONFIG.papers_dir}. Run scripts/download_papers.py first.")
        return 1

    collection = get_collection(reset=args.reset)
    print(f"Ingesting {len(pdfs)} papers into collection {CONFIG.collection_name!r} "
          f"(chunk_size={CONFIG.chunk_size}, overlap={CONFIG.chunk_overlap})")

    total_chunks = 0
    t0 = time.perf_counter()
    for i, pdf_path in enumerate(pdfs, 1):
        arxiv_id = pdf_path.stem
        chunks = chunk_pdf(pdf_path, arxiv_id)
        add_chunks(collection, chunks)
        total_chunks += len(chunks)
        print(f"  [{i}/{len(pdfs)}] {arxiv_id}: {len(chunks)} chunks")

    elapsed = time.perf_counter() - t0
    print(f"\nDone. {total_chunks} chunks from {len(pdfs)} papers in {elapsed:.1f}s.")
    print(f"Collection now holds {collection.count()} chunks at {CONFIG.chroma_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
