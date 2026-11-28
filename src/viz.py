"""Topic trend analysis and visualization utilities (T12).

Computes quarterly topic counts, yearly topic shares, and rising/falling
topic growth tables between two fixed periods using first-version dates
(never `update_date`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

SEED = 42
TOPIC_COL_CANDIDATES = ("topic", "topic_id", "cluster", "cluster_id", "label")

# Muted palette consistent with src/eda.py
RISING_PALETTE = ["#1D4ED8", "#0EA5E9", "#059669", "#7C3AED", "#D97706", "#0F766E"]
FALLING_PALETTE = ["#DC2626", "#EA580C", "#B45309", "#9333EA", "#475569", "#BE123C"]
MULTI_PALETTE = [
    "#2563EB",
    "#D97706",
    "#059669",
    "#DC2626",
    "#7C3AED",
    "#0891B2",
    "#CA8A04",
    "#475569",
]


def _resolve_topic_column(df: pd.DataFrame, topic_col: str | None) -> str:
    if topic_col is not None:
        if topic_col not in df.columns:
            raise ValueError(f"Topic column '{topic_col}' not found in dataframe.")
        return topic_col
    for cand in TOPIC_COL_CANDIDATES:
        if cand in df.columns:
            return cand
    raise ValueError(
        f"No topic column found. Pass `topic_col` or provide one of {TOPIC_COL_CANDIDATES}."
    )


def _format_topic_labels(
    topic_ids: list[int],
    df: pd.DataFrame,
    topic_col: str,
    topic_labels: dict[int, str] | None = None,
) -> dict[int, str]:
    """Build concise display labels per topic id from an explicit dict or dataframe column."""
    labels: dict[int, str] = {}

    if topic_labels:
        for k, v in topic_labels.items():
            tid = int(k)
            if isinstance(v, (list, tuple)):
                labels[tid] = f"T{tid}: " + ", ".join(str(w) for w in v[:3])
            else:
                text = str(v).strip()
                labels[tid] = text if text else f"Topic {tid}"

    # Fill missing labels from an optional label/keywords column on df
    for col in ("topic_label", "topic_name", "keywords"):
        if col in df.columns:
            inferred = (
                df[[topic_col, col]]
                .dropna()
                .drop_duplicates(subset=[topic_col])
                .set_index(topic_col)[col]
            )
            for tid_raw, val in inferred.items():
                tid = int(tid_raw)
                if tid not in labels and str(val).strip():
                    labels[tid] = str(val).strip()

    for tid in topic_ids:
        labels.setdefault(int(tid), f"Topic {int(tid)}")
    return labels


def _is_partial_quarter(max_date: pd.Timestamp, min_days_missing: int = 15) -> bool:
    quarter_end = max_date.to_period("Q").end_time.normalize()
    return (quarter_end - max_date.normalize()).days >= min_days_missing


def topic_trends(
    df: pd.DataFrame,
    topic_col: str | None = None,
    date_col: str = "date",
    topic_labels: dict[int, str] | None = None,
    early_period: tuple[int, int] = (2018, 2020),
    late_period: tuple[int, int] = (2024, 2026),
    exclude_noise: bool = True,
    noise_label: int = -1,
    min_topic_docs: int = 1,
    drop_partial_quarter: bool = True,
) -> dict[str, Any]:
    """Compute quarterly counts, yearly shares, and rising/falling topic growth tables.

    Parameters
    ----------
    df : pd.DataFrame
        Corpus table containing first-version `date` and a topic assignment column.
    topic_col : str | None
        Column with integer topic ids. Auto-detected if None.
    date_col : str
        First-version date column (`versions[0].created`). Fails loudly if missing.
    topic_labels : dict[int, str | list[str]] | None
        Optional mapping from topic_id to human label or list of top keywords.
    early_period, late_period : tuple[int, int]
        Inclusive year bounds compared for topic share growth.
    exclude_noise : bool
        If True, drop `noise_label` (-1 from HDBSCAN) before computing shares and rankings.
    min_topic_docs : int
        Minimum total documents for a topic to appear in the growth table.
    drop_partial_quarter : bool
        If True, drop an incomplete trailing quarter (e.g. snapshot ending mid-quarter)
        from `quarterly_counts` so raw count plots do not show an artificial end drop.
    """
    if date_col not in df.columns:
        raise ValueError(
            f"Date column '{date_col}' not found. Trend analysis requires the first-version "
            "submission date (not update_date)."
        )
    tcol = _resolve_topic_column(df, topic_col)

    work = df[[date_col, tcol]].copy()
    for extra in ("topic_label", "topic_name", "keywords"):
        if extra in df.columns:
            work[extra] = df[extra]

    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col, tcol]).copy()
    if work.empty:
        raise ValueError("No valid rows remain after dropping missing dates/topics.")

    work[tcol] = work[tcol].astype(int)
    work["year"] = work[date_col].dt.year.astype(int)
    work["year_quarter"] = work[date_col].dt.to_period("Q").astype(str)

    n_docs = len(work)
    noise_mask = work[tcol] == noise_label
    n_noise = int(noise_mask.sum())
    noise_by_year = (
        work.assign(is_noise=noise_mask)
        .groupby("year")["is_noise"]
        .agg(total_docs="size", noise_docs="sum")
    )
    noise_by_year["noise_share_pct"] = (
        noise_by_year["noise_docs"] / noise_by_year["total_docs"] * 100.0
    ).round(2)

    active = work[~noise_mask].copy() if exclude_noise else work.copy()
    if active.empty:
        raise ValueError("All documents were labeled as noise; cannot compute topic trends.")

    # Quarterly counts (drop incomplete trailing quarter if requested)
    max_date = active[date_col].max()
    dropped_quarter: str | None = None
    q_source = active
    if drop_partial_quarter and _is_partial_quarter(max_date):
        last_q = str(max_date.to_period("Q"))
        if active["year_quarter"].nunique() > 1:
            q_source = active[active["year_quarter"] != last_q]
            dropped_quarter = last_q

    quarterly_counts = (
        q_source.groupby(["year_quarter", tcol])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    # Yearly counts and yearly share (%) among active documents
    yearly_counts = (
        active.groupby(["year", tcol]).size().unstack(fill_value=0).sort_index()
    )
    yearly_totals = yearly_counts.sum(axis=1)
    yearly_share = yearly_counts.div(yearly_totals, axis=0) * 100.0

    # Growth between the two fixed periods (pooled share of active documents)
    early_mask = active["year"].between(early_period[0], early_period[1])
    late_mask = active["year"].between(late_period[0], late_period[1])
    early_total = int(early_mask.sum())
    late_total = int(late_mask.sum())
    if early_total == 0 or late_total == 0:
        raise ValueError(
            f"Empty comparison period: early {early_period} has {early_total} docs, "
            f"late {late_period} has {late_total} docs."
        )

    early_counts = active.loc[early_mask, tcol].value_counts()
    late_counts = active.loc[late_mask, tcol].value_counts()
    total_counts = active[tcol].value_counts()

    topic_ids = sorted(int(tid) for tid in total_counts.index)
    labels_map = _format_topic_labels(topic_ids, active, tcol, topic_labels)

    rows = []
    for tid in topic_ids:
        tot = int(total_counts.get(tid, 0))
        if tot < min_topic_docs:
            continue
        e_docs = int(early_counts.get(tid, 0))
        l_docs = int(late_counts.get(tid, 0))
        e_share = e_docs / early_total * 100.0
        l_share = l_docs / late_total * 100.0
        delta_pp = l_share - e_share
        rel_growth = (delta_pp / e_share * 100.0) if e_share > 0 else np.nan
        direction = "rising" if delta_pp > 0 else ("falling" if delta_pp < 0 else "flat")
        rows.append(
            {
                "topic_id": tid,
                "label": labels_map[tid],
                "total_docs": tot,
                "early_docs": e_docs,
                "late_docs": l_docs,
                "early_share_pct": round(e_share, 3),
                "late_share_pct": round(l_share, 3),
                "share_change_pp": round(delta_pp, 3),
                "relative_growth_pct": round(rel_growth, 1) if pd.notna(rel_growth) else np.nan,
                "direction": direction,
            }
        )

    growth_table = (
        pd.DataFrame(rows)
        .sort_values("share_change_pp", ascending=False)
        .reset_index(drop=True)
    )
    rising = growth_table[growth_table["share_change_pp"] > 0].reset_index(drop=True)
    falling = (
        growth_table[growth_table["share_change_pp"] < 0]
        .sort_values("share_change_pp", ascending=True)
        .reset_index(drop=True)
    )

    return {
        "quarterly_counts": quarterly_counts,
        "yearly_counts": yearly_counts,
        "yearly_share": yearly_share,
        "growth_table": growth_table,
        "rising": rising,
        "falling": falling,
        "labels": labels_map,
        "noise_summary": {
            "noise_docs": n_noise,
            "noise_share_pct": round(n_noise / n_docs * 100.0, 2),
            "by_year": noise_by_year,
        },
        "meta": {
            "n_docs": n_docs,
            "n_active_docs": len(active),
            "n_topics": len(topic_ids),
            "date_min": str(active[date_col].min().date()),
            "date_max": str(max_date.date()),
            "early_period": early_period,
            "late_period": late_period,
            "dropped_partial_quarter": dropped_quarter,
        },
    }


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


def _save_fig(fig: plt.Figure, out_path: Path | None) -> None:
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")


def _truncate(text: str, max_len: int = 42) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "..."


def plot_quarterly_counts(
    trends: dict[str, Any],
    top_k: int = 6,
    topic_ids: list[int] | None = None,
    out_path: Path | None = None,
) -> plt.Figure:
    """Line chart of quarterly paper counts for selected or largest topics."""
    q_counts: pd.DataFrame = trends["quarterly_counts"]
    labels: dict[int, str] = trends["labels"]
    meta: dict[str, Any] = trends["meta"]

    if topic_ids is None:
        chosen = q_counts.sum(axis=0).sort_values(ascending=False).head(top_k).index.tolist()
    else:
        chosen = [int(t) for t in topic_ids if int(t) in q_counts.columns]

    quarters = q_counts.index.tolist()
    x = np.arange(len(quarters))

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for i, tid in enumerate(chosen):
        color = MULTI_PALETTE[i % len(MULTI_PALETTE)]
        ax.plot(
            x,
            q_counts[tid].to_numpy(),
            linewidth=2.0,
            color=color,
            label=_truncate(labels.get(int(tid), f"Topic {tid}")),
        )

    # Show Q1 labels (or every step on short spans) to keep the x-axis readable
    tick_idx = [i for i, q in enumerate(quarters) if q.endswith("Q1")]
    if len(tick_idx) < 2:
        step = max(1, len(quarters) // 8)
        tick_idx = list(range(0, len(quarters), step))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([quarters[i] for i in tick_idx])

    ax.set_title(
        f"Quarterly Paper Counts: Top {len(chosen)} Topics (First Submission Date)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Quarter (versions[0].created)")
    ax.set_ylabel("Papers per quarter")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax)
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
        fontsize=8.5,
    )

    if meta.get("dropped_partial_quarter"):
        ax.annotate(
            f"Note: partial trailing quarter {meta['dropped_partial_quarter']} excluded "
            f"(snapshot through {meta['date_max']}).",
            xy=(0.0, -0.16),
            xycoords="axes fraction",
            fontsize=8.5,
            color="#64748B",
        )

    fig.tight_layout()
    _save_fig(fig, out_path)
    return fig


def plot_yearly_share_trends(
    trends: dict[str, Any],
    top_n: int = 5,
    out_path: Path | None = None,
) -> plt.Figure:
    """Two-panel yearly share chart showing top rising and top falling topics."""
    yearly_share: pd.DataFrame = trends["yearly_share"]
    rising: pd.DataFrame = trends["rising"].head(top_n)
    falling: pd.DataFrame = trends["falling"].head(top_n)
    meta: dict[str, Any] = trends["meta"]
    years = yearly_share.index.to_numpy()
    e0, e1 = meta["early_period"]
    l0, l1 = meta["late_period"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.8), sharey=True)

    # Left: Rising topics
    for i, (_, row) in enumerate(rising.iterrows()):
        tid = int(row["topic_id"])
        lbl = f"{_truncate(row['label'], 38)} ({row['share_change_pp']:+.1f} pp)"
        ax1.plot(
            years,
            yearly_share[tid].to_numpy(),
            marker="o",
            markersize=4,
            linewidth=2.0,
            color=RISING_PALETTE[i % len(RISING_PALETTE)],
            label=lbl,
        )
    ax1.set_title(f"Top Rising Topics ({e0}-{e1} vs {l0}-{l1})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("First-version year")
    ax1.set_ylabel("Share of active papers (%)")
    ax1.set_xticks(years)
    _style_axes(ax1)
    if not rising.empty:
        ax1.legend(
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.0, -0.17),
            borderaxespad=0.0,
            fontsize=8.5,
        )

    # Right: Falling topics
    for i, (_, row) in enumerate(falling.iterrows()):
        tid = int(row["topic_id"])
        lbl = f"{_truncate(row['label'], 38)} ({row['share_change_pp']:+.1f} pp)"
        ax2.plot(
            years,
            yearly_share[tid].to_numpy(),
            marker="o",
            markersize=4,
            linewidth=2.0,
            color=FALLING_PALETTE[i % len(FALLING_PALETTE)],
            label=lbl,
        )
    ax2.set_title(f"Top Falling Topics ({e0}-{e1} vs {l0}-{l1})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("First-version year")
    ax2.set_xticks(years)
    _style_axes(ax2)
    if not falling.empty:
        ax2.legend(
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.0, -0.17),
            borderaxespad=0.0,
            fontsize=8.5,
        )

    fig.suptitle(
        "Yearly Topic Share Dynamics (Normalized per Year)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    _save_fig(fig, out_path)
    return fig


def export_trend_table(
    trends: dict[str, Any],
    csv_path: str | Path = Path("reports/topic_trends_summary.csv"),
    tex_path: str | Path | None = None,
    top_n: int = 5,
) -> Path:
    """Write the full growth table to CSV and optionally a top rising/falling LaTeX snippet."""
    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    growth_df: pd.DataFrame = trends["growth_table"]
    growth_df.to_csv(csv_out, index=False)

    if tex_path is not None:
        tex_out = Path(tex_path)
        tex_out.parent.mkdir(parents=True, exist_ok=True)
        e0, e1 = trends["meta"]["early_period"]
        l0, l1 = trends["meta"]["late_period"]
        summary = pd.concat(
            [trends["rising"].head(top_n), trends["falling"].head(top_n)],
            ignore_index=True,
        )
        cols = [
            "topic_id",
            "label",
            "total_docs",
            "early_share_pct",
            "late_share_pct",
            "share_change_pp",
            "direction",
        ]
        renamed = summary[cols].rename(
            columns={
                "topic_id": "ID",
                "label": "Topic",
                "total_docs": "Papers",
                "early_share_pct": f"{e0}-{e1} (%)",
                "late_share_pct": f"{l0}-{l1} (%)",
                "share_change_pp": "Change (pp)",
                "direction": "Trend",
            }
        )
        tex_out.write_text(
            renamed.to_latex(index=False, float_format="%.2f", escape=True),
            encoding="utf-8",
        )
    return csv_out


def _read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p, dtype={"id": str})
    raise ValueError(f"Unsupported file format '{p.suffix}'. Expected .parquet or .csv.")


def load_topic_keywords(path: str | Path | None) -> dict[int, str] | None:
    """Load optional topic labels/keywords from a JSON dict or CSV file."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Keywords/labels file not found: {p}")

    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        out: dict[int, str] = {}
        for k, v in raw.items():
            tid = int(k)
            if isinstance(v, list):
                out[tid] = f"T{tid}: " + ", ".join(str(w) for w in v[:3])
            elif isinstance(v, dict):
                lbl = v.get("label") or v.get("name") or v.get("keywords")
                if isinstance(lbl, list):
                    out[tid] = f"T{tid}: " + ", ".join(str(w) for w in lbl[:3])
                else:
                    out[tid] = str(lbl)
            else:
                out[tid] = str(v)
        return out

    if p.suffix.lower() == ".csv":
        tbl = pd.read_csv(p)
        tcol = _resolve_topic_column(tbl, None)
        lcol = next((c for c in ("label", "topic_label", "name", "keywords") if c in tbl.columns), None)
        if lcol is None:
            raise ValueError(f"No label/keywords column found in {p}.")
        return {int(r[tcol]): str(r[lcol]) for _, r in tbl.iterrows()}

    raise ValueError(f"Unsupported keywords format '{p.suffix}'. Expected .json or .csv.")


def load_corpus_with_topics(
    topics_path: str | Path,
    corpus_path: str | Path | None = None,
    topic_col: str | None = None,
) -> pd.DataFrame:
    """Load topic assignments and merge with corpus dates on `id` when needed."""
    topics_df = _read_table(topics_path)
    tcol = _resolve_topic_column(topics_df, topic_col)

    if "date" in topics_df.columns:
        return topics_df

    if corpus_path is None:
        raise ValueError(
            "Topic assignments file has no 'date' column; pass `--corpus` to join dates by `id`."
        )
    if "id" not in topics_df.columns:
        raise ValueError("Topic assignments file must contain an 'id' column to join with corpus.")

    corpus_df = _read_table(corpus_path)
    if "id" not in corpus_df.columns or "date" not in corpus_df.columns:
        raise ValueError("Corpus file must contain 'id' and 'date' columns.")

    left = topics_df.assign(id=topics_df["id"].astype(str))
    right = corpus_df[["id", "date"]].assign(id=corpus_df["id"].astype(str)).drop_duplicates("id")
    merged = left.merge(right, on="id", how="inner")
    if merged.empty:
        raise ValueError("Zero matching paper IDs between topic assignments and corpus.")
    return merged


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute topic trend tables and figures (T12).")
    parser.add_argument("--topics", type=Path, required=True, help="Parquet/CSV with document topic ids.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/interim/arxiv_cs_lg_2018.parquet"),
        help="Cleaned corpus parquet with first-version `date` (used if topics file lacks `date`).",
    )
    parser.add_argument("--keywords", type=Path, default=None, help="Optional JSON/CSV of topic labels or keywords.")
    parser.add_argument("--topic-col", type=str, default=None, help="Topic column name (auto-detected if omitted).")
    parser.add_argument("--early-start", type=int, default=2018)
    parser.add_argument("--early-end", type=int, default=2020)
    parser.add_argument("--late-start", type=int, default=2024)
    parser.add_argument("--late-end", type=int, default=2026)
    parser.add_argument("--min-docs", type=int, default=50, help="Minimum docs for a topic in the growth table.")
    parser.add_argument("--top-k", type=int, default=6, help="Number of topics on the quarterly counts chart.")
    parser.add_argument("--top-n", type=int, default=5, help="Rising/falling topics per panel on the yearly share chart.")
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--table-out", type=Path, default=Path("reports/topic_trends_summary.csv"))
    parser.add_argument("--tex-out", type=Path, default=Path("reports/topic_trends_top.tex"))
    return parser


def main() -> None:
    args = _build_cli().parse_args()
    df = load_corpus_with_topics(args.topics, corpus_path=args.corpus, topic_col=args.topic_col)
    labels = load_topic_keywords(args.keywords)

    trends = topic_trends(
        df,
        topic_col=args.topic_col,
        topic_labels=labels,
        early_period=(args.early_start, args.early_end),
        late_period=(args.late_start, args.late_end),
        min_topic_docs=args.min_docs,
    )

    q_path = args.figures_dir / "trends_quarterly_counts.png"
    y_path = args.figures_dir / "trends_yearly_share.png"
    plot_quarterly_counts(trends, top_k=args.top_k, out_path=q_path)
    plot_yearly_share_trends(trends, top_n=args.top_n, out_path=y_path)
    plt.close("all")

    csv_path = export_trend_table(trends, csv_path=args.table_out, tex_path=args.tex_out, top_n=args.top_n)

    meta = trends["meta"]
    noise = trends["noise_summary"]
    print(
        f"[viz] Processed {meta['n_docs']:,} docs ({meta['n_active_docs']:,} active, "
        f"{noise['noise_share_pct']:.1f}% noise) across {meta['n_topics']} topics."
    )
    print(f"[viz] Saved figures -> {q_path}, {y_path}")
    print(f"[viz] Saved summary table -> {csv_path}")
    print("\nTop rising topics:")
    print(trends["rising"].head(args.top_n)[["topic_id", "label", "early_share_pct", "late_share_pct", "share_change_pp"]].to_string(index=False))
    print("\nTop falling topics:")
    print(trends["falling"].head(args.top_n)[["topic_id", "label", "early_share_pct", "late_share_pct", "share_change_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
