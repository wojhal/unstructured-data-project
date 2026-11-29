"""Counts over the FULL arXiv snapshot, to justify domain and timeframe selection.

Streams `arxiv-metadata-oai-snapshot.json` once (about 2.5M records) and keeps only
counts per (first-submission year, category). No abstracts are stored, so the output
is a small CSV that can be committed and used without the 5.7 GB raw file.

Usage (from the project root, raw file in data/raw/):
    python -m src.eda_full
    python -m src.eda_full --raw data/raw/arxiv-metadata-oai-snapshot.json \
        --out reports/eda_full_counts.csv

Output columns (one row per year and category):
    year               first-submission year (versions[0].created); 0 = date missing/unparseable
    category           arXiv tag such as cs.LG, or '__ALL__' for all papers of that year
    field              top-level field: part before the dot (cs, math, stat, eess, ...),
                       or the whole tag for old-style tags (hep-th, astro-ph, ...)
    n_tagged           papers carrying this tag anywhere in `categories`
    n_primary          papers whose FIRST tag is this one
    n_empty_abstract   among n_tagged: abstracts shorter than MIN_ABSTRACT_CHARS

For '__ALL__', n_tagged = n_primary = all papers of that year.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from src.data import DEFAULT_RAW_JSON, parse_first_version_date

DEFAULT_OUT = Path("reports/eda_full_counts.csv")
ALL_LABEL = "__ALL__"
MIN_ABSTRACT_CHARS = 20  # shorter (after strip) counts as an empty abstract
UNKNOWN_YEAR = 0
PROGRESS_EVERY = 250_000


def field_of(category: str) -> str:
    """Top-level field of an arXiv tag: 'cs.LG' -> 'cs', 'hep-th' -> 'hep-th'"""
    return category.split(".", 1)[0]


def aggregate_counts(records: Iterable[dict]) -> dict[tuple[int, str], list[int]]:
    """Count papers per (year, category). Values: [n_tagged, n_primary, n_empty_abstract]."""
    counts: dict[tuple[int, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    for doc in records:
        first_dt = parse_first_version_date(doc)
        year = int(first_dt.year) if first_dt is not None else UNKNOWN_YEAR

        abstract = doc.get("abstract")
        empty = int(not isinstance(abstract, str) or len(abstract.strip()) < MIN_ABSTRACT_CHARS)

        tags = (doc.get("categories") or "").split()
        # '__ALL__' row: every paper once, even papers without any category
        row = counts[(year, ALL_LABEL)]
        row[0] += 1
        row[1] += 1
        row[2] += empty

        for position, tag in enumerate(dict.fromkeys(tags)):  # unique tags, original order
            row = counts[(year, tag)]
            row[0] += 1
            row[1] += int(position == 0)
            row[2] += empty
    return counts


def stream_records(json_path: Path) -> Iterable[dict]:
    """Yield one parsed JSON record per line of the snapshot."""
    n = 0
    with json_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            n += 1
            if n % PROGRESS_EVERY == 0:
                print(f"[eda_full] {n:,} records read...")
            yield json.loads(line)
    print(f"[eda_full] Done: {n:,} records read.")


def write_counts(counts: dict[tuple[int, str], list[int]], out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["year", "category", "field", "n_tagged", "n_primary", "n_empty_abstract"])
        for (year, category), (tagged, primary, empty) in sorted(counts.items()):
            field = ALL_LABEL if category == ALL_LABEL else field_of(category)
            writer.writerow([year, category, field, tagged, primary, empty])
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-year category counts over the full arXiv snapshot.")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_JSON)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.raw.exists():
        raise FileNotFoundError(
            f"Raw file not found: {args.raw}. See README 'How to obtain the data'."
        )
    counts = aggregate_counts(stream_records(args.raw))
    out = write_counts(counts, args.out)
    total = sum(v[0] for (y, c), v in counts.items() if c == ALL_LABEL)
    print(f"[eda_full] {total:,} papers, {len(counts):,} (year, category) rows -> {out}")


if __name__ == "__main__":
    main()