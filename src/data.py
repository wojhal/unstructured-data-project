"""Data streaming, cleaning, sampling, and stratified splitting for the arXiv cs.LG corpus.

Covers:
- T2 (feat/au-data): Stream arXiv JSON snapshot, filter cs.LG & first-version year >= 2018,
  clean LaTeX abstracts, save interim Parquet, and create a stratified 5k repo sample.
- T3 (feat/au-split): Drop exact duplicates, build an 80/10/10 year-stratified split (seed 42),
  and persist/reload the fixed split ID list.
"""

from __future__ import annotations

import argparse
from datetime import timezone
import email.utils
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_SEED = 42
DEFAULT_RAW_JSON = Path("data/raw/arxiv-metadata-oai-snapshot.json")
DEFAULT_INTERIM_PARQUET = Path("data/interim/arxiv_cs_lg_2018.parquet")
DEFAULT_SAMPLE_PARQUET = Path("data/sample/arxiv_cs_lg_sample_5k.parquet")
DEFAULT_SPLIT_CSV = Path("data/splits/split_ids.csv")

# Precompiled regular expressions for fast LaTeX cleaning over 200k+ abstracts
_RE_LATEX_ENV = re.compile(
    r"\\begin\{(?:equation|align|gather|multline|eqnarray)\*?\}.*?"
    r"\\end\{(?:equation|align|gather|multline|eqnarray)\*?\}",
    flags=re.DOTALL,
)
_RE_DISPLAY_MATH = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]", flags=re.DOTALL)
_RE_INLINE_MATH = re.compile(r"\$.*?\$|\\\(.*?\\\)", flags=re.DOTALL)
_RE_FORMAT_CMD = re.compile(
    r"\\(?:textbf|textit|emph|textrm|text|texttt|underline|mathrm)\{([^}]*)\}"
)
_RE_ACCENT_CMD = re.compile(r'\\["\'`^~=.](?:\{([a-zA-Z])\}|([a-zA-Z]))')
_RE_LATEX_CMD = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?")
_RE_REPEATED_MATH = re.compile(r"(?:\[MATH\]\s*){2,}")
_RE_WHITESPACE = re.compile(r"\s+")


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def clean_abstract(text: str) -> str:
    """Clean an arXiv abstract by replacing LaTeX math with [MATH] and normalizing whitespace."""
    if not isinstance(text, str) or not text:
        return ""

    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = _RE_LATEX_ENV.sub(" [MATH] ", text)
    text = _RE_DISPLAY_MATH.sub(" [MATH] ", text)
    text = _RE_INLINE_MATH.sub(" [MATH] ", text)
    text = _RE_FORMAT_CMD.sub(r" \1 ", text)
    text = _RE_ACCENT_CMD.sub(lambda m: m.group(1) or m.group(2) or "", text)
    text = _RE_LATEX_CMD.sub(" ", text)
    text = _RE_REPEATED_MATH.sub("[MATH] ", text)
    text = _RE_WHITESPACE.sub(" ", text).strip()
    return text


def parse_first_version_date(doc: dict[str, Any]) -> pd.Timestamp | None:
    """Extract the first-version submission timestamp from versions[0]['created'].

    Strictly avoids `update_date` (revision timestamp) so temporal trend analyses
    reflect when a paper first appeared on arXiv.
    """
    versions = doc.get("versions")
    if not isinstance(versions, list) or not versions:
        return None

    created_raw = versions[0].get("created")
    if not isinstance(created_raw, str) or not created_raw.strip():
        return None

    try:
        dt = email.utils.parsedate_to_datetime(created_raw)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return pd.Timestamp(dt)
    except (TypeError, ValueError):
        parsed = pd.to_datetime(created_raw, utc=True, errors="coerce")
        if pd.isna(parsed):
            return None
        return parsed.tz_localize(None)


def stream_and_filter_arxiv(
    json_path: str | Path = DEFAULT_RAW_JSON,
    target_category: str = "cs.LG",
    min_year: int = 2018,
    max_records: int | None = None,
    log_every: int = 250_000,
) -> pd.DataFrame:
    """Stream arXiv JSON Lines snapshot and filter by category and first-version year.

    Fails loudly if the raw snapshot is missing (no synthetic data fallback).
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(
            f"Raw arXiv metadata file not found at '{json_path}'.\n"
            "Download it via Kaggle CLI:\n"
            "  kaggle datasets download -d Cornell-University/arxiv -p data/raw --unzip"
        )

    records: list[dict[str, Any]] = []
    scanned = 0
    skipped_missing_date = 0

    with json_path.open("r", encoding="utf-8") as handle:
        for line_idx, line in enumerate(handle, start=1):
            scanned = line_idx
            doc = json.loads(line)

            if line_idx == 1 and "versions" not in doc:
                raise ValueError(
                    "Unexpected JSON schema: missing 'versions' field in the first record. "
                    "Verify that this is the official Cornell-University/arxiv OAI snapshot."
                )

            categories = doc.get("categories") or ""
            cat_tokens = categories.split()
            if target_category not in cat_tokens:
                continue

            first_dt = parse_first_version_date(doc)
            if first_dt is None:
                skipped_missing_date += 1
                continue

            if first_dt.year < min_year:
                continue

            raw_abstract = doc.get("abstract") or ""
            title = _RE_WHITESPACE.sub(" ", (doc.get("title") or "")).strip()

            records.append(
                {
                    "id": str(doc.get("id", "")).strip(),
                    "title": title,
                    "abstract": raw_abstract,
                    "clean_abstract": clean_abstract(raw_abstract),
                    "categories": categories.strip(),
                    "primary_category": cat_tokens[0],
                    "date": first_dt,
                    "update_date": str(doc.get("update_date") or ""),
                }
            )

            if log_every and line_idx % log_every == 0:
                print(f"[data] Scanned {line_idx:,} lines | Kept {len(records):,} records")

            if max_records is not None and len(records) >= max_records:
                break

    if not records:
        raise ValueError(
            f"No records matched category='{target_category}' and first-version year >= {min_year} "
            f"after scanning {scanned:,} lines."
        )

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year.astype("int32")
    df["year_month"] = df["date"].dt.strftime("%Y-%m")
    df["year_quarter"] = df["date"].dt.year.astype(str) + "Q" + df["date"].dt.quarter.astype(str)

    print(
        f"[data] Finished streaming {scanned:,} lines -> kept {len(df):,} records "
        f"(skipped {skipped_missing_date:,} missing/invalid dates) | "
        f"Range: {df['date'].min().date()} to {df['date'].max().date()}"
    )
    return df


def build_interim_dataset(
    raw_json_path: str | Path = DEFAULT_RAW_JSON,
    interim_parquet_path: str | Path = DEFAULT_INTERIM_PARQUET,
    target_category: str = "cs.LG",
    min_year: int = 2018,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Build or load the cleaned interim Parquet dataset."""
    interim_parquet_path = Path(interim_parquet_path)
    if interim_parquet_path.exists() and not overwrite:
        print(f"[data] Loading cached interim dataset: {interim_parquet_path}")
        return pd.read_parquet(interim_parquet_path)

    df = stream_and_filter_arxiv(
        json_path=raw_json_path,
        target_category=target_category,
        min_year=min_year,
    )
    interim_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(interim_parquet_path, index=False)
    print(f"[data] Saved interim Parquet ({len(df):,} rows) -> {interim_parquet_path}")
    return df


def create_stratified_sample(
    df: pd.DataFrame,
    n_samples: int = 5000,
    output_path: str | Path | None = DEFAULT_SAMPLE_PARQUET,
    stratify_col: str = "year",
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Create a reproducible real sample stratified by publication year."""
    if len(df) <= n_samples:
        sample_df = df.copy().reset_index(drop=True)
    else:
        strata_counts = df[stratify_col].value_counts()
        rare_strata = strata_counts[strata_counts < 2].index.tolist()
        eligible = df[~df[stratify_col].isin(rare_strata)] if rare_strata else df

        sample_df, _ = train_test_split(
            eligible,
            train_size=n_samples,
            stratify=eligible[stratify_col],
            random_state=seed,
        )
        sample_df = sample_df.sort_values(["date", "id"]).reset_index(drop=True)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sample_df.to_parquet(output_path, index=False)
        print(f"[data] Saved stratified sample ({len(sample_df):,} rows) -> {output_path}")

    return sample_df


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove empty abstracts, exact duplicate IDs, and exact duplicate cleaned abstracts."""
    initial_rows = len(df)
    work = df.copy()

    non_empty_mask = work["clean_abstract"].fillna("").str.strip().str.len() > 0
    dropped_empty = int((~non_empty_mask).sum())
    work = work[non_empty_mask]

    sort_cols = [c for c in ("date", "id") if c in work.columns]
    if sort_cols:
        work = work.sort_values(sort_cols, ascending=True)

    before_id = len(work)
    work = work.drop_duplicates(subset=["id"], keep="first")
    dropped_dup_id = before_id - len(work)

    before_abs = len(work)
    work = work.drop_duplicates(subset=["clean_abstract"], keep="first")
    dropped_dup_abstract = before_abs - len(work)

    work = work.reset_index(drop=True)
    stats = {
        "initial_rows": initial_rows,
        "dropped_empty_abstract": dropped_empty,
        "dropped_duplicate_id": dropped_dup_id,
        "dropped_duplicate_abstract": dropped_dup_abstract,
        "final_rows": len(work),
    }
    print(
        f"[split] Deduplication: {initial_rows:,} -> {len(work):,} rows "
        f"(empty={dropped_empty:,}, dup_id={dropped_dup_id:,}, dup_abstract={dropped_dup_abstract:,})"
    )
    return work, stats


def create_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    stratify_col: str = "year",
    seed: int = DEFAULT_SEED,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a fixed 80/10/10 train/val/test split stratified by publication year."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    dedup_stats: dict[str, int] = {}
    if deduplicate:
        work, dedup_stats = drop_exact_duplicates(df)
    else:
        work = df.copy().reset_index(drop=True)

    year_counts = work[stratify_col].value_counts()
    tiny_years = year_counts[year_counts < 3].index.tolist()
    if tiny_years:
        print(f"[split] Warning: dropping strata with < 3 samples: {tiny_years}")
        work = work[~work[stratify_col].isin(tiny_years)].reset_index(drop=True)

    train_df, temp_df = train_test_split(
        work[["id", stratify_col]],
        train_size=train_ratio,
        stratify=work[stratify_col],
        random_state=seed,
    )

    val_share_of_temp = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_share_of_temp,
        stratify=temp_df[stratify_col],
        random_state=seed,
    )

    split_ids = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )

    train_ids, val_ids, test_ids = set(train_df["id"]), set(val_df["id"]), set(test_df["id"])
    assert train_ids.isdisjoint(val_ids), "Overlap detected between train and val!"
    assert train_ids.isdisjoint(test_ids), "Overlap detected between train and test!"
    assert val_ids.isdisjoint(test_ids), "Overlap detected between val and test!"

    per_year_table = (
        split_ids.pivot_table(
            index=stratify_col, columns="split", values="id", aggfunc="count", fill_value=0
        )
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    per_year_table["total"] = per_year_table.sum(axis=1)

    summary = {
        "seed": seed,
        "deduplication": dedup_stats,
        "counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "total": len(split_ids),
        },
        "per_year": per_year_table,
    }
    return split_ids, summary


def save_split_ids(
    split_ids: pd.DataFrame,
    output_path: str | Path = DEFAULT_SPLIT_CSV,
) -> Path:
    """Save the fixed split ID list to CSV for version control."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    split_ids[["id", "year", "split"]].to_csv(output_path, index=False)
    print(f"[split] Saved split IDs ({len(split_ids):,} rows) -> {output_path}")
    return output_path


def load_dataset(parquet_path: str | Path = DEFAULT_INTERIM_PARQUET) -> pd.DataFrame:
    """Load a cleaned Parquet corpus, failing loudly if missing."""
    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{parquet_path}'. "
            "Run `python -m src.data prepare` or download the interim parquet from the shared Drive."
        )
    return pd.read_parquet(parquet_path)


def load_with_splits(
    parquet_path: str | Path = DEFAULT_INTERIM_PARQUET,
    split_ids_path: str | Path = DEFAULT_SPLIT_CSV,
) -> pd.DataFrame:
    """Load the cleaned dataset and attach fixed train/val/test split labels.

    Rows are aligned strictly to `split_ids.csv` order so indices remain consistent
    across embeddings and downstream models.
    """
    split_ids_path = Path(split_ids_path)
    if not split_ids_path.exists():
        raise FileNotFoundError(
            f"Split IDs file not found at '{split_ids_path}'. "
            "Run `python -m src.data split` first."
        )

    df = load_dataset(parquet_path)
    splits = pd.read_csv(split_ids_path, dtype={"id": str, "split": str})

    df = df.assign(id=df["id"].astype(str)).drop_duplicates(subset=["id"], keep="first")
    merged = splits[["id", "split"]].merge(df, on="id", how="inner", validate="one_to_one")

    if len(merged) != len(splits):
        missing = len(splits) - len(merged)
        print(
            f"[data] Note: matched {len(merged):,} / {len(splits):,} split IDs "
            f"({missing:,} IDs not present in '{parquet_path}')."
        )
    return merged


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="arXiv cs.LG data pipeline (T2 & T3).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="T2: Stream raw JSON, clean, save interim & 5k sample.")
    p_prep.add_argument("--raw-json", type=Path, default=DEFAULT_RAW_JSON)
    p_prep.add_argument("--interim-out", type=Path, default=DEFAULT_INTERIM_PARQUET)
    p_prep.add_argument("--sample-out", type=Path, default=DEFAULT_SAMPLE_PARQUET)
    p_prep.add_argument("--sample-size", type=int, default=5000)
    p_prep.add_argument("--dev-sample-size", type=int, default=0)
    p_prep.add_argument("--dev-sample-out", type=Path, default=Path("data/interim/arxiv_cs_lg_dev_30k.parquet"))
    p_prep.add_argument("--category", type=str, default="cs.LG")
    p_prep.add_argument("--min-year", type=int, default=2018)
    p_prep.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_prep.add_argument("--overwrite", action="store_true")

    p_split = sub.add_parser("split", help="T3: Deduplicate and create 80/10/10 year-stratified split.")
    p_split.add_argument("--input-parquet", type=Path, default=DEFAULT_INTERIM_PARQUET)
    p_split.add_argument("--split-out", type=Path, default=DEFAULT_SPLIT_CSV)
    p_split.add_argument("--seed", type=int, default=DEFAULT_SEED)

    return parser


def main() -> None:
    args = _build_cli().parse_args()
    set_global_seed(args.seed)

    if args.command == "prepare":
        df = build_interim_dataset(
            raw_json_path=args.raw_json,
            interim_parquet_path=args.interim_out,
            target_category=args.category,
            min_year=args.min_year,
            overwrite=args.overwrite,
        )
        create_stratified_sample(
            df=df,
            n_samples=args.sample_size,
            output_path=args.sample_out,
            seed=args.seed,
        )
        if args.dev_sample_size > 0:
            create_stratified_sample(
                df=df,
                n_samples=args.dev_sample_size,
                output_path=args.dev_sample_out,
                seed=args.seed,
            )

    elif args.command == "split":
        df = load_dataset(args.input_parquet)
        split_ids, summary = create_stratified_splits(df, seed=args.seed)
        save_split_ids(split_ids, args.split_out)
        print("\n=== Split Summary (ready for README) ===")
        print(summary["per_year"])
        print("\nTotals:", summary["counts"])


if __name__ == "__main__":
    main()
