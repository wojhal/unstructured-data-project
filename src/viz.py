"""Topic trend analysis and visualization utilities (T12).

Computes quarterly (or monthly/yearly) topic counts, yearly topic shares,
and rising/falling topic growth tables between two fixed periods using
first-version submission dates (never `update_date`).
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


def _normalize_topic_series(series: pd.Series) -> tuple[pd.Series, bool]:
    """Keep integer topic ids as int, and string stand-ins (e.g. primary_category) as str."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(str), False
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int), True
    return series.astype(str).str.strip(), False


def _format_topic_labels(
    topic_ids: list[Any],
    df: pd.DataFrame,
    topic_col: str,
    is_numeric: bool,
    topic_labels: dict[Any, Any] | None = None,
) -> dict[Any, str]:
    """Build concise display labels per topic id from an explicit dict or dataframe column."""
    labels: dict[Any, str] = {}

    if topic_labels:
        for k, v in topic_labels.items():
            key = int(k) if is_numeric else str(k).strip()
            if isinstance(v, (list, tuple)):
                prefix = f"T{key}: " if is_numeric else f"{key}: "
                labels[key] = prefix + ", ".join(str(w) for w in v[:3])
            else:
                text = str(v).strip()
                labels[key] = text if text else (f"Topic {key}" if is_numeric else str(key))

    for col in ("topic_label", "topic_name", "keywords"):
        if col in df.columns:
            inferred = (
                df[[topic_col, col]]
                .dropna()
                .drop_duplicates(subset=[topic_col])
                .set_index(topic_col)[col]
            )
            for tid_raw, val in inferred.items():
                key = int(tid_raw) if is_numeric else str(tid_raw).strip()
                if key not in labels and str(val).strip():
                    labels[key] = str(val).strip()

    for tid in topic_ids:
        default_lbl = f"Topic {tid}" if is_numeric else str(tid)
        labels.setdefault(tid, default_lbl)
    return labels


def _is_partial_period(max_date: pd.Timestamp, freq: str = "Q") -> bool:
    norm_freq = freq.upper()
    if norm_freq == "Q":
        period_end = max_date.to_period("Q").end_time.normalize()
        return (period_end - max_date.normalize()).days >= 15
    if norm_freq == "M":
        period_end = max_date.to_period("M").end_time.normalize()
        return (period_end - max_date.normalize()).days >= 5
    if norm_freq in ("Y", "A"):
        return (max_date.month, max_date.day) < (12, 31)
    return False


def _prepare_work_frame(
    df: pd.DataFrame,
    topic_col: str | None,
    date_col: str,
    exclude_noise: bool,
    noise_label: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, str, bool, dict[str, Any]]:
    if date_col not in df.columns:
        raise ValueError(
            f"Date column '{date_col}' not found. Trend analysis requires the first-version "
            "submission date (not update_date)."
        )
    tcol = _resolve_topic_column(df, topic_col)

    cols = [date_col, tcol]
    for extra in ("topic_label", "topic_name", "keywords"):
        if extra in df.columns and extra not in cols:
            cols.append(extra)

    work = df[cols].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col, tcol]).copy()
    if work.empty:
        raise ValueError("No valid rows remain after dropping missing dates/topics.")

    work[tcol], is_numeric = _normalize_topic_series(work[tcol])
    work["year"] = work[date_col].dt.year.astype(int)

    n_docs = len(work)
    noise_val = int(noise_label) if is_numeric and isinstance(noise_label, (int, np.integer)) else str(noise_label)
    noise_mask = work[tcol] == noise_val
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

    noise_summary = {
        "noise_docs": n_noise,
        "noise_share_pct": round(n_noise / n_docs * 100.0, 2),
        "by_year": noise_by_year,
    }
    return work, active, tcol, is_numeric, noise_summary


def rising_falling(
    df: pd.DataFrame,
    topic_col: str | None = None,
    period_a: tuple[int, int] = (2019, 2021),
    period_b: tuple[int, int] = (2023, 2025),
    date_col: str = "date",
    topic_labels: dict[Any, Any] | None = None,
    exclude_noise: bool = True,
    noise_label: Any = -1,
    min_topic_docs: int = 1,
) -> pd.DataFrame:
    """Compute percentage-point share change between two inclusive year periods.

    Returns a DataFrame sorted descending by `share_change_pp` (rising topics first,
    falling topics last). Supports both integer topic IDs and string labels such as
    `primary_category`.
    """
    _, active, tcol, is_numeric, _ = _prepare_work_frame(
        df=df,
        topic_col=topic_col,
        date_col=date_col,
        exclude_noise=exclude_noise,
        noise_label=noise_label,
    )

    early_mask = active["year"].between(period_a[0], period_a[1])
    late_mask = active["year"].between(period_b[0], period_b[1])
    early_total = int(early_mask.sum())
    late_total = int(late_mask.sum())
    if early_total == 0 or late_total == 0:
        raise ValueError(
            f"Empty comparison period: period_a {period_a} has {early_total} docs, "
            f"period_b {period_b} has {late_total} docs."
        )

    early_counts = active.loc[early_mask, tcol].value_counts()
    late_counts = active.loc[late_mask, tcol].value_counts()
    total_counts = active[tcol].value_counts()

    topic_ids = sorted(total_counts.index.tolist())
    labels_map = _format_topic_labels(topic_ids, active, tcol, is_numeric, topic_labels)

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
    # prevent empty rows before DataFrame building
    if not rows:
        raise ValueError(
            f"No topic has at least min_topic_docs={min_topic_docs} documents "
            f"(largest topic has {int(total_counts.max())}). Lower min_topic_docs."
        )
    return (
        pd.DataFrame(rows)
        .sort_values("share_change_pp", ascending=False)
        .reset_index(drop=True)
    )


def topic_trends(
    df: pd.DataFrame,
    topic_col: str | None = None,
    freq: str = "Q",
    date_col: str = "date",
    topic_labels: dict[Any, Any] | None = None,
    early_period: tuple[int, int] = (2019, 2021),
    late_period: tuple[int, int] = (2023, 2025),
    exclude_noise: bool = True,
    noise_label: Any = -1,
    min_topic_docs: int = 50,
    drop_partial_quarter: bool = True,
    drop_partial_year: bool = True,
) -> dict[str, Any]:
    """Compute periodic counts, yearly shares, and rising/falling topic growth tables.

    Parameters
    ----------
    df : pd.DataFrame
        Corpus table containing first-version `date` and a topic column (integer topic
        IDs or string stand-ins such as `primary_category`).
    topic_col : str | None
        Column with topic assignments. Auto-detected if None.
    freq : str
        Pandas period frequency for `period_counts` / `quarterly_counts` (default `'Q'`).
    date_col : str
        First-version date column (`versions[0].created`). Fails loudly if missing.
    topic_labels : dict[Any, str | list[str]] | None
        Optional mapping from topic id/code to display label or list of top keywords.
    early_period, late_period : tuple[int, int]
        Inclusive year bounds passed to `rising_falling()`.
    exclude_noise : bool
        If True, drop `noise_label` (-1 from HDBSCAN) before computing shares and rankings.
    min_topic_docs : int
        Minimum total documents for a topic to appear in the growth table.
    drop_partial_quarter : bool
        If True, drop an incomplete trailing period (e.g. `2026Q4` when data ends Oct 15).
    drop_partial_year : bool
        If True, drop an incomplete trailing year (e.g. `2026` when data ends Oct 15)
        from `yearly_counts` and `yearly_share`. If False, keep it and flag it in `meta`.
    """
    work, active, tcol, is_numeric, noise_summary = _prepare_work_frame(
        df=df,
        topic_col=topic_col,
        date_col=date_col,
        exclude_noise=exclude_noise,
        noise_label=noise_label,
    )

    norm_freq = freq.upper()
    active["period"] = active[date_col].dt.to_period(norm_freq).astype(str)
    max_date = active[date_col].max()

    # Periodic counts (quarterly by default), dropping incomplete trailing period if requested
    dropped_period: str | None = None
    p_source = active
    if drop_partial_quarter and _is_partial_period(max_date, freq=norm_freq):
        last_p = str(max_date.to_period(norm_freq))
        if active["period"].nunique() > 1:
            p_source = active[active["period"] != last_p]
            dropped_period = last_p

    period_counts = (
        p_source.groupby(["period", tcol])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    # Yearly counts and yearly share (%) among active documents
    partial_year: int | None = None
    dropped_year: int | None = None
    y_source = active
    if _is_partial_period(max_date, freq="Y"):
        partial_year = int(max_date.year)
        if drop_partial_year and active["year"].nunique() > 1:
            y_source = active[active["year"] != partial_year]
            dropped_year = partial_year

    yearly_counts = (
        y_source.groupby(["year", tcol]).size().unstack(fill_value=0).sort_index()
    )
    yearly_totals = yearly_counts.sum(axis=1)
    yearly_share = yearly_counts.div(yearly_totals, axis=0) * 100.0

    growth_table = rising_falling(
        df=active,
        topic_col=tcol,
        period_a=early_period,
        period_b=late_period,
        date_col=date_col,
        topic_labels=topic_labels,
        exclude_noise=False,
        min_topic_docs=min_topic_docs,
    )
    rising = growth_table[growth_table["share_change_pp"] > 0].reset_index(drop=True)
    falling = (
        growth_table[growth_table["share_change_pp"] < 0]
        .sort_values("share_change_pp", ascending=True)
        .reset_index(drop=True)
    )

    topic_ids = sorted(active[tcol].unique().tolist())
    labels_map = _format_topic_labels(topic_ids, active, tcol, is_numeric, topic_labels)

    return {
        "quarterly_counts": period_counts,
        "period_counts": period_counts,
        "yearly_counts": yearly_counts,
        "yearly_share": yearly_share,
        "growth_table": growth_table,
        "rising": rising,
        "falling": falling,
        "labels": labels_map,
        "noise_summary": noise_summary,
        "meta": {
            "n_docs": len(work),
            "n_active_docs": len(active),
            "n_topics": len(topic_ids),
            "freq": norm_freq,
            "date_min": str(active[date_col].min().date()),
            "date_max": str(max_date.date()),
            "early_period": early_period,
            "late_period": late_period,
            "dropped_partial_quarter": dropped_period,
            "dropped_partial_year": dropped_year,
            "partial_year": partial_year,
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
    topic_ids: list[Any] | None = None,
    out_path: Path | None = None,
) -> plt.Figure:
    """Line chart of periodic (default quarterly) paper counts for top or chosen topics."""
    q_counts: pd.DataFrame = trends["quarterly_counts"]
    labels: dict[Any, str] = trends["labels"]
    meta: dict[str, Any] = trends["meta"]

    if topic_ids is None:
        chosen = q_counts.sum(axis=0).sort_values(ascending=False).head(top_k).index.tolist()
    else:
        chosen = [t for t in topic_ids if t in q_counts.columns]

    periods = q_counts.index.tolist()
    x = np.arange(len(periods))

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for i, tid in enumerate(chosen):
        color = MULTI_PALETTE[i % len(MULTI_PALETTE)]
        ax.plot(
            x,
            q_counts[tid].to_numpy(),
            linewidth=2.0,
            color=color,
            label=_truncate(labels.get(tid, str(tid))),
        )

    tick_idx = [i for i, p in enumerate(periods) if p.endswith("Q1") or p.endswith("-01")]
    if len(tick_idx) < 2:
        step = max(1, len(periods) // 8)
        tick_idx = list(range(0, len(periods), step))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([periods[i] for i in tick_idx])

    freq_label = "Quarterly" if meta.get("freq", "Q") == "Q" else f"Periodic ({meta.get('freq')})"
    ax.set_title(
        f"{freq_label} Paper Counts: Top {len(chosen)} Topics (First Submission Date)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Period (versions[0].created)")
    ax.set_ylabel("Papers per period")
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
            f"Note: incomplete trailing period {meta['dropped_partial_quarter']} excluded "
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
    max_dt = pd.Timestamp(meta["date_max"])
    is_partial_end = (max_dt.month, max_dt.day) < (12, 31)
    end_day_mon = f"{max_dt.day} {max_dt.strftime('%b')}"
    dropped_yr = meta.get("dropped_partial_year")
    year_labels = [
        f"{y}\n(to {end_day_mon})"
        if (is_partial_end and dropped_yr is None and int(y) == max_dt.year)
        else str(y)
        for y in years
    ]

    e0, e1 = meta["early_period"]
    l0, l1 = meta["late_period"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 6.0), sharey=True)

    for i, (_, row) in enumerate(rising.iterrows()):
        tid = row["topic_id"]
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
    ax1.set_xticklabels(year_labels)
    _style_axes(ax1)
    if not rising.empty:
        ax1.legend(
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.0, -0.20),
            borderaxespad=0.0,
            fontsize=8.5,
        )

    for i, (_, row) in enumerate(falling.iterrows()):
        tid = row["topic_id"]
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
    ax2.set_xticklabels(year_labels)
    _style_axes(ax2)
    if not falling.empty:
        ax2.legend(
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.0, -0.20),
            borderaxespad=0.0,
            fontsize=8.5,
        )

    fig.suptitle(
        "Yearly Topic Share Dynamics (Normalized per Year)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.96))

    if is_partial_end:
        if dropped_yr is not None:
            note = f"Note: partial year {max_dt.year} (to {end_day_mon} {max_dt.year}) excluded."
        else:
            note = f"Note: {max_dt.year} is partial (to {end_day_mon} {max_dt.year})."
        fig.text(0.01, 0.005, note, fontsize=8.5, color="#64748B")

    _save_fig(fig, out_path)
    return fig


def plot_rising_falling_bar(
    trends: dict[str, Any],
    top_n: int = 8,
    out_path: Path | None = None,
) -> plt.Figure:
    """Diverging horizontal bar chart of the top rising and top falling topics (pp change)."""
    rising = trends["rising"].head(top_n)
    falling = trends["falling"].head(top_n).sort_values("share_change_pp", ascending=False)
    combined = pd.concat([rising, falling], ignore_index=True)
    plot_df = combined.iloc[::-1].reset_index(drop=True)

    meta = trends["meta"]
    e0, e1 = meta["early_period"]
    l0, l1 = meta["late_period"]
    max_dt = pd.Timestamp(meta["date_max"])
    is_partial_end = (max_dt.month, max_dt.day) < (12, 31)

    colors = ["#2563EB" if v >= 0 else "#DC2626" for v in plot_df["share_change_pp"]]
    labels = [_truncate(lbl, 40) for lbl in plot_df["label"]]
    vals = plot_df["share_change_pp"].to_numpy()

    fig, ax = plt.subplots(figsize=(10.8, max(5.2, len(plot_df) * 0.36 + 1.4)))
    bars = ax.barh(labels, vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(0.0, color="#334155", linewidth=1.0)

    span = max(abs(vals.min()), abs(vals.max()), 1.0)
    for bar, v in zip(bars, vals):
        offset = span * 0.025
        ha = "left" if v >= 0 else "right"
        x_pos = v + offset if v >= 0 else v - offset
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.2f} pp",
            va="center",
            ha=ha,
            fontsize=8.3,
            color="#1E293B",
        )

    ax.set_xlim(min(vals.min(), 0.0) - span * 0.24, max(vals.max(), 0.0) + span * 0.24)
    ax.set_title(
        f"Biggest Topic Share Shifts: {e0}-{e1} vs {l0}-{l1} (Percentage Points)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Share change (percentage points of active papers)")
    ax.tick_params(axis="y", labelsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    if is_partial_end:
        end_day_mon = f"{max_dt.day} {max_dt.strftime('%b')}"
        fig.text(
            0.01,
            0.005,
            f"Note: comparison uses complete years ({e0}-{e1} vs {l0}-{l1}); partial {max_dt.year} (to {end_day_mon} {max_dt.year}) excluded.",
            fontsize=8.5,
            color="#64748B",
        )
    _save_fig(fig, out_path)
    return fig


def export_topic_counts_per_year(
    df: pd.DataFrame,
    topic_col: str | None = None,
    date_col: str = "date",
    topic_labels: dict[Any, Any] | None = None,
    csv_path: str | Path = Path("reports/topic_counts_per_year.csv"),
    noise_label: Any = -1,
) -> pd.DataFrame:
    """Build and save a topic-per-year counts table (including noise row and partial-year tag)."""
    work, _, tcol, is_numeric, _ = _prepare_work_frame(
        df=df,
        topic_col=topic_col,
        date_col=date_col,
        exclude_noise=False,
        noise_label=noise_label,
    )
    max_dt = work[date_col].max()
    is_partial = _is_partial_period(max_dt, freq="Y")
    partial_yr = int(max_dt.year) if is_partial else None

    piv = work.groupby([tcol, "year"]).size().unstack(fill_value=0)
    years = sorted(int(y) for y in piv.columns)
    piv = piv[years]

    noise_val = int(noise_label) if is_numeric and isinstance(noise_label, (int, np.integer)) else str(noise_label)
    active_ids = [tid for tid in piv.index if tid != noise_val]
    labels_map = _format_topic_labels(active_ids, work, tcol, is_numeric, topic_labels)

    out = piv.copy()
    out["total"] = out.sum(axis=1)
    # Sort active topics by total docs descending, place noise row at the bottom if present
    active_part = out.loc[active_ids].sort_values("total", ascending=False)
    if noise_val in out.index:
        out = pd.concat([active_part, out.loc[[noise_val]]])
    else:
        out = active_part

    year_renames = {
        y: (f"{y}_partial" if partial_yr is not None and y == partial_yr else str(y))
        for y in years
    }
    out = out.rename(columns=year_renames).reset_index().rename(columns={tcol: "topic_id"})
    out.insert(
        1,
        "label",
        [
            "Noise (-1)" if tid == noise_val else labels_map.get(tid, str(tid))
            for tid in out["topic_id"]
        ],
    )

    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(csv_out, index=False)
    return out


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


def load_topic_keywords(path: str | Path | None) -> dict[Any, str] | None:
    """Load optional topic labels/keywords from a JSON dict or CSV file."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Keywords/labels file not found: {p}")

    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        out: dict[Any, str] = {}
        for k, v in raw.items():
            key: Any = int(k) if str(k).lstrip("-").isdigit() else str(k)
            if isinstance(v, list):
                prefix = f"T{key}: " if isinstance(key, int) else f"{key}: "
                out[key] = prefix + ", ".join(str(w) for w in v[:3])
            elif isinstance(v, dict):
                lbl = v.get("label") or v.get("name") or v.get("keywords")
                if isinstance(lbl, list):
                    prefix = f"T{key}: " if isinstance(key, int) else f"{key}: "
                    out[key] = prefix + ", ".join(str(w) for w in lbl[:3])
                else:
                    out[key] = str(lbl)
            else:
                out[key] = str(v)
        return out

    if p.suffix.lower() == ".csv":
        tbl = pd.read_csv(p)
        tcol = _resolve_topic_column(tbl, None)
        lcol = next((c for c in ("label", "topic_label", "name", "keywords") if c in tbl.columns), None)
        if lcol is None:
            raise ValueError(f"No label/keywords column found in {p}.")
        return {r[tcol]: str(r[lcol]) for _, r in tbl.iterrows()}

    raise ValueError(f"Unsupported keywords format '{p.suffix}'. Expected .json or .csv.")


def _warn_if_train_only(df: pd.DataFrame) -> None:
    if "split" not in df.columns:
        return
    splits_present = set(df["split"].dropna().astype(str).str.strip().str.lower().unique())
    if splits_present == {"train"}:
        print(
            "[viz] WARNING: Topics file contains only the 'train' split (val/test missing). "
            "Trends will cover only ~80% of the corpus."
        )


def load_corpus_with_topics(
    topics_path: str | Path,
    corpus_path: str | Path | None = None,
    topic_col: str | None = None,
) -> pd.DataFrame:
    """Load topic assignments and merge with corpus dates on `id` when needed."""
    topics_df = _read_table(topics_path)
    _resolve_topic_column(topics_df, topic_col)

    if "date" in topics_df.columns:
        _warn_if_train_only(topics_df)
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

    n_topics = len(left)
    n_matched = len(merged)
    n_corpus = len(right)
    match_pct = (n_matched / n_topics * 100.0) if n_topics else 0.0
    corpus_pct = (n_matched / n_corpus * 100.0) if n_corpus else 0.0
    print(
        f"[viz] Matched {n_matched:,} / {n_topics:,} topic rows ({match_pct:.1f}%) "
        f"against corpus ({n_corpus:,} papers, {corpus_pct:.1f}% corpus coverage)."
    )
    if match_pct < 95.0:
        print(
            f"[viz] WARNING: Only {match_pct:.1f}% of topic rows ({n_matched:,}/{n_topics:,}) "
            "matched the corpus (< 95%). Verify string IDs with dtype={'id': str}."
        )
    elif corpus_pct < 95.0:
        print(
            f"[viz] WARNING: Matched topic rows cover only {corpus_pct:.1f}% of the corpus "
            f"({n_matched:,}/{n_corpus:,}, < 95%)."
        )
    _warn_if_train_only(merged)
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
    parser.add_argument("--freq", type=str, default="Q", help="Time bucket frequency (default: Q).")
    parser.add_argument("--early-start", type=int, default=2019)
    parser.add_argument("--early-end", type=int, default=2021)
    parser.add_argument("--late-start", type=int, default=2023)
    parser.add_argument("--late-end", type=int, default=2025)
    parser.add_argument("--min-docs", type=int, default=50, help="Minimum docs for a topic in the growth table.")
    parser.add_argument("--top-k", type=int, default=6, help="Number of topics on the quarterly counts chart.")
    parser.add_argument("--top-n", type=int, default=5, help="Rising/falling topics per panel on the yearly share chart.")
    parser.add_argument("--keep-partial-year", action="store_true", help="Keep incomplete trailing year in yearly plots.")
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--table-out", type=Path, default=Path("reports/topic_trends_summary.csv"))
    parser.add_argument("--counts-out", type=Path, default=Path("reports/topic_counts_per_year.csv"))
    parser.add_argument("--tex-out", type=Path, default=Path("reports/topic_trends_top.tex"))
    return parser


def main() -> None:
    args = _build_cli().parse_args()
    df = load_corpus_with_topics(args.topics, corpus_path=args.corpus, topic_col=args.topic_col)
    labels = load_topic_keywords(args.keywords)

    trends = topic_trends(
        df,
        topic_col=args.topic_col,
        freq=args.freq,
        topic_labels=labels,
        early_period=(args.early_start, args.early_end),
        late_period=(args.late_start, args.late_end),
        min_topic_docs=args.min_docs,
        drop_partial_year=not args.keep_partial_year,
    )

    q_path = args.figures_dir / "trends_quarterly_counts.png"
    y_path = args.figures_dir / "trends_yearly_share.png"
    b_path = args.figures_dir / "trends_rising_falling_bar.png"
    plot_quarterly_counts(trends, top_k=args.top_k, out_path=q_path)
    plot_yearly_share_trends(trends, top_n=args.top_n, out_path=y_path)
    plot_rising_falling_bar(trends, top_n=max(args.top_n, 8), out_path=b_path)
    plt.close("all")

    csv_path = export_trend_table(trends, csv_path=args.table_out, tex_path=args.tex_out, top_n=args.top_n)
    export_topic_counts_per_year(
        df,
        topic_col=args.topic_col,
        topic_labels=labels,
        csv_path=args.counts_out,
    )

    meta = trends["meta"]
    noise = trends["noise_summary"]
    print(
        f"[viz] Processed {meta['n_docs']:,} docs ({meta['n_active_docs']:,} active, "
        f"{noise['noise_share_pct']:.1f}% noise) across {meta['n_topics']} topics."
    )
    print(f"[viz] Saved figures -> {q_path}, {y_path}, {b_path}")
    print(f"[viz] Saved tables -> {csv_path}, {args.counts_out}")
    print("\nTop rising topics:")
    print(trends["rising"].head(args.top_n)[["topic_id", "label", "early_share_pct", "late_share_pct", "share_change_pp"]].to_string(index=False))
    print("\nTop falling topics:")
    print(trends["falling"].head(args.top_n)[["topic_id", "label", "early_share_pct", "late_share_pct", "share_change_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
