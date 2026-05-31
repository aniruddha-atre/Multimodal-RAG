"""
Download recent robotics papers from ArXiv into data/papers/ and write data/metadata.json.

"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import arxiv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-papers", type=int, default=30)
    parser.add_argument(
        "--since",
        type=str,
        default="2025-01-01",
        help="Only keep papers published on/after this date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data"),
        help="Output directory; PDFs go to {out-dir}/papers, metadata to {out-dir}/metadata.json",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="cat:cs.RO",
        help="ArXiv search query.",
    )
    parser.add_argument(
        "--max-pdf-mb",
        type=int,
        default=50,
        help="Skip individual PDFs larger than this many MB.",
    )
    return parser.parse_args()


def short_id(entry_id: str) -> str:
    # entry_id looks like "http://arxiv.org/abs/2503.12345v2" — keep the bare id.
    tail = entry_id.rsplit("/", 1)[-1]
    return tail.split("v")[0]


def main() -> int:
    args = parse_args()
    since = dt.datetime.fromisoformat(args.since).replace(tzinfo=dt.timezone.utc)

    papers_dir: Path = args.out_dir / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    metadata_path: Path = args.out_dir / "metadata.json"

    client = arxiv.Client(page_size=50, delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query=args.query,
        max_results=args.num_papers * 5,  # over-fetch; some may be filtered/skipped
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    records: list[dict] = []
    seen_ids: set[str] = set()

    print(f"Querying ArXiv: query={args.query!r}, since={args.since}, target={args.num_papers}")
    for result in client.results(search):
        if len(records) >= args.num_papers:
            break

        published = result.published
        if published < since:
            # Sorted descending by submitted date — any further results are older.
            print(f"Reached cutoff date {args.since}; stopping.")
            break

        arxiv_id = short_id(result.entry_id)
        if arxiv_id in seen_ids:
            continue
        seen_ids.add(arxiv_id)

        pdf_path = papers_dir / f"{arxiv_id}.pdf"
        if pdf_path.exists():
            print(f"  [skip] {arxiv_id} (already downloaded)")
        else:
            try:
                result.download_pdf(dirpath=str(papers_dir), filename=f"{arxiv_id}.pdf")
            except Exception as e:
                print(f"  [fail] {arxiv_id}: {e}")
                continue

            size_mb = pdf_path.stat().st_size / (1024 * 1024)
            if size_mb > args.max_pdf_mb:
                print(f"  [skip] {arxiv_id} ({size_mb:.1f}MB > {args.max_pdf_mb}MB cap); removing")
                pdf_path.unlink()
                continue
            print(f"  [ok]   {arxiv_id} ({size_mb:.1f}MB) — {result.title[:80]}")

        records.append(
            {
                "arxiv_id": arxiv_id,
                "title": result.title,
                "authors": [a.name for a in result.authors],
                "abstract": result.summary,
                "published": result.published.isoformat(),
                "updated": result.updated.isoformat(),
                "categories": result.categories,
                "primary_category": result.primary_category,
                "pdf_url": result.pdf_url,
                "local_path": str(pdf_path.relative_to(args.out_dir.parent) if args.out_dir.parent != Path() else pdf_path),
            }
        )

    if not records:
        print("No papers downloaded.", file=sys.stderr)
        return 1

    tmp_path = metadata_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    os.replace(tmp_path, metadata_path)

    print(f"\nDone. {len(records)} papers in {papers_dir}, metadata at {metadata_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
