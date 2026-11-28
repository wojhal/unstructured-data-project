"""Exploratory data analysis helpers and plots for the arXiv cs.LG corpus (T6)."""

from __future__ import annotations

from collections import Counter
from html import escape
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

SEED = 42

# Palette used across EDA figures
COLOR_MAIN = "#2563EB"
COLOR_MUTED = "#64748B"
COLOR_ACCENT = "#D97706"
COLOR_LIGHT = "#93C5FD"
COLOR_HIGHLIGHT = "#1E40AF"

# Official arXiv category names (https://arxiv.org/category_taxonomy)
CATEGORY_NAMES: dict[str, str] = {
    "cs.LG": "Machine Learning",
    "cs.AI": "Artificial Intelligence",
    "stat.ML": "Machine Learning",
    "cs.CV": "Computer Vision and Pattern Recognition",
    "cs.CL": "Computation and Language",
    "cs.CR": "Cryptography and Security",
    "math.OC": "Optimization and Control",
    "cs.RO": "Robotics",
    "eess.IV": "Image and Video Processing",
    "eess.SP": "Signal Processing",
    "cs.IR": "Information Retrieval",
    "cs.NE": "Neural and Evolutionary Computing",
    "eess.AS": "Audio and Speech Processing",
    "cs.SD": "Sound",
    "eess.SY": "Systems and Control",
    "cs.SY": "Systems and Control",
    "cs.DC": "Distributed, Parallel, and Cluster Computing",
    "cs.CY": "Computers and Society",
    "cs.IT": "Information Theory",
    "math.IT": "Information Theory",
    "stat.ME": "Methodology",
    "cs.HC": "Human-Computer Interaction",
    "cs.SI": "Social and Information Networks",
    "math.ST": "Statistics Theory",
    "stat.TH": "Statistics Theory",
    "quant-ph": "Quantum Physics",
    "cs.SE": "Software Engineering",
    "cs.GT": "Computer Science and Game Theory",
    "cs.CE": "Computational Engineering, Finance, and Science",
    "cs.DB": "Databases",
    "cs.DS": "Data Structures and Algorithms",
    "cs.LO": "Logic in Computer Science",
    "cs.MA": "Multiagent Systems",
    "q-bio.NC": "Neurons and Cognition",
    "q-bio.QM": "Quantitative Methods",
    "physics.data-an": "Data Analysis, Statistics and Probability",
}


def format_category_label(code: str) -> str:
    """Map an arXiv category code to 'code: Full Name', falling back to code itself."""
    name = CATEGORY_NAMES.get(code)
    return f"{code}: {name}" if name else code


def find_project_root() -> Path:
    """Locate repository root whether called from root or from notebooks/."""
    cwd = Path.cwd().resolve()
    for p in (cwd, *cwd.parents):
        if (p / ".git").exists() or (p / "requirements.txt").exists():
            return p
    return cwd


def load_eda_dataframe(data_path: str | Path) -> pd.DataFrame:
    """Load the parquet file and derive helper columns needed by EDA plots."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Parquet file not found: {path}. "
            "Check DATA_PATH at the top of the notebook."
        )

    df = pd.read_parquet(path)
    required = {"id", "title", "abstract", "clean_abstract", "categories", "date", "year"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["year"].astype(int)
    if "year_month" not in df.columns:
        df["year_month"] = df["date"].dt.strftime("%Y-%m")
    if "primary_category" not in df.columns:
        df["primary_category"] = (
            df["categories"].fillna("").str.split().str[0].fillna("")
        )

    clean = df["clean_abstract"].fillna("").astype(str)
    df["word_count"] = clean.str.split().str.len()
    df["n_categories"] = df["categories"].fillna("").str.split().str.len()
    df["has_math"] = clean.str.contains(r"\[MATH\]", regex=True)
    return df


def load_split_summary(
    split_ids_path: str | Path = Path("data/splits/split_ids.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load data/splits/split_ids.csv and return overall and per-year split counts."""
    path = Path(split_ids_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Split file not found: {path}. Run `python -m src.data split` first."
        )

    splits = pd.read_csv(path, dtype={"id": str, "split": str})
    order = ["train", "val", "test"]
    counts = splits["split"].value_counts().reindex(order, fill_value=0)
    total = int(counts.sum())

    overall = pd.DataFrame(
        {
            "split": [*order, "Total"],
            "papers": [int(counts[s]) for s in order] + [total],
            "share_pct": [round(counts[s] / total * 100.0, 2) for s in order] + [100.0],
        }
    )

    per_year = (
        splits.pivot_table(
            index="year", columns="split", values="id", aggfunc="count", fill_value=0
        )
        .reindex(columns=order, fill_value=0)
        .sort_index()
    )
    per_year["total"] = per_year.sum(axis=1)
    return overall, per_year


def select_raw_examples(df: pd.DataFrame, n: int = 5, seed: int = SEED) -> pd.DataFrame:
    """Pick n reproducible abstracts, mixing entries with and without LaTeX math."""
    rng = np.random.default_rng(seed)
    has_latex = df["abstract"].fillna("").str.contains(r"\$", regex=True)

    n_math = min(3, n, int(has_latex.sum()))
    n_plain = min(n - n_math, int((~has_latex).sum()))

    idx_math = rng.choice(df.index[has_latex].to_numpy(), size=n_math, replace=False)
    idx_plain = rng.choice(df.index[~has_latex].to_numpy(), size=n_plain, replace=False)
    chosen = np.concatenate([idx_math, idx_plain])

    cols = ["id", "year", "categories", "title", "abstract", "clean_abstract"]
    return df.loc[chosen, cols].reset_index(drop=True)


def render_side_by_side_html(examples: pd.DataFrame) -> str:
    """Format original and cleaned abstracts side by side as an HTML table."""
    rows = []
    for _, r in examples.iterrows():
        meta = (
            f"<strong>{escape(str(r['id']))}</strong> ({int(r['year'])})<br>"
            f"<code>{escape(str(r['categories']))}</code><br>"
            f"<em>{escape(str(r['title']))}</em>"
        )
        raw_html = escape(str(r["abstract"]))
        clean_html = escape(str(r["clean_abstract"]))
        rows.append(
            "<tr>"
            f"<td style='vertical-align:top; width:20%; padding:8px; border:1px solid #ddd;'>{meta}</td>"
            f"<td style='vertical-align:top; width:40%; padding:8px; border:1px solid #ddd; white-space:pre-wrap; font-family:monospace; font-size:12px;'>{raw_html}</td>"
            f"<td style='vertical-align:top; width:40%; padding:8px; border:1px solid #ddd; font-size:13px;'>{clean_html}</td>"
            "</tr>"
        )

    header = (
        "<thead><tr>"
        "<th style='text-align:left; padding:8px; border:1px solid #ddd; background:#f8fafc;'>Paper</th>"
        "<th style='text-align:left; padding:8px; border:1px solid #ddd; background:#f8fafc;'>Original abstract</th>"
        "<th style='text-align:left; padding:8px; border:1px solid #ddd; background:#f8fafc;'>Cleaned abstract</th>"
        "</tr></thead>"
    )
    return (
        "<table style='border-collapse:collapse; width:100%; table-layout:fixed;'>"
        f"{header}<tbody>{''.join(rows)}</tbody></table>"
    )


def category_counts(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Split the whitespace-separated categories column and count occurrences."""
    counts = Counter(
        cat for row in df["categories"].dropna().astype(str) for cat in row.split()
    )
    top = counts.most_common(top_n)
    out = pd.DataFrame(top, columns=["category", "count"])
    out["label"] = out["category"].map(format_category_label)
    out["share_pct"] = out["count"] / len(df) * 100.0
    return out[["category", "label", "count", "share_pct"]]


def data_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Check for missing values, empty abstracts, duplicates, and very short texts."""
    raw = df["abstract"].fillna("").astype(str)
    clean = df["clean_abstract"].fillna("").astype(str)
    wc = df["word_count"]
    n = len(df)

    checks = [
        ("Total rows", n),
        ("Null values (any required column)", int(df[["id", "title", "abstract", "clean_abstract", "categories", "date", "year"]].isna().any(axis=1).sum())),
        ("Empty raw abstracts", int((raw.str.strip() == "").sum())),
        ("Empty cleaned abstracts", int((clean.str.strip() == "").sum())),
        ("Duplicate paper IDs", int(df.duplicated(subset=["id"]).sum())),
        ("Duplicate raw abstracts", int(df.duplicated(subset=["abstract"]).sum())),
        ("Duplicate cleaned abstracts", int(df.duplicated(subset=["clean_abstract"]).sum())),
        ("Duplicate titles (case-insensitive)", int(df["title"].fillna("").str.strip().str.lower().duplicated().sum())),
        ("Very short abstracts (< 30 words)", int((wc < 30).sum())),
        ("Short abstracts (< 50 words)", int((wc < 50).sum())),
        ("Abstracts with LaTeX replaced by [MATH]", int(df["has_math"].sum())),
    ]
    out = pd.DataFrame(checks, columns=["check", "count"])
    out["share_pct"] = (out["count"] / n * 100.0).round(2)
    return out


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


def _save_fig(fig: plt.Figure, out_path: Path | None) -> None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")


def plot_abstract_length(
    df: pd.DataFrame, out_path: Path | None = None
) -> tuple[plt.Figure, pd.Series]:
    """Histogram of word counts in clean_abstract with summary lines."""
    wc = df["word_count"]
    median = float(wc.median())
    mean = float(wc.mean())
    p95 = float(wc.quantile(0.95))

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.hist(wc, bins=50, color=COLOR_MAIN, alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.axvline(median, color="#0F172A", linestyle="-", linewidth=1.6, label=f"Median: {median:.0f} words")
    ax.axvline(mean, color=COLOR_ACCENT, linestyle="--", linewidth=1.6, label=f"Mean: {mean:.1f} words")
    ax.axvline(p95, color="#DC2626", linestyle=":", linewidth=1.5, label=f"95th pct: {p95:.0f} words")

    ax.set_title(f"Distribution of Abstract Lengths (n = {len(df):,})", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Word count (clean_abstract)")
    ax.set_ylabel("Number of papers")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax)
    ax.legend(frameon=False, loc="upper right")

    stats = wc.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    fig.tight_layout()
    _save_fig(fig, out_path)
    return fig, stats


def plot_papers_per_year(
    df: pd.DataFrame, out_path: Path | None = None
) -> tuple[plt.Figure, pd.Series]:
    """Bar chart of paper volume by first-version submission year."""
    counts = df["year"].value_counts().sort_index()
    max_date = df["date"].max()
    last_year = int(counts.index.max())
    is_partial_year = max_date.month < 12 or max_date.day < 15

    colors = [
        COLOR_LIGHT if (is_partial_year and yr == last_year) else COLOR_MAIN
        for yr in counts.index
    ]
    labels = [
        f"{yr}*" if (is_partial_year and yr == last_year) else str(yr)
        for yr in counts.index
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=0.7)
    if is_partial_year:
        bars[-1].set_hatch("//")
        bars[-1].set_edgecolor(COLOR_HIGHLIGHT)

    max_val = counts.max()
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_val * 0.015,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#1E293B",
        )

    ax.set_ylim(0, max_val * 1.13)
    ax.set_title("cs.LG Papers per Year (by First Submission Date)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("First-version year")
    ax.set_ylabel("Number of papers")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax)

    if is_partial_year:
        ax.annotate(
            f"*{last_year} is a partial year (snapshot through {max_date.strftime('%b %d, %Y')}).",
            xy=(0.0, -0.16),
            xycoords="axes fraction",
            fontsize=8.5,
            color=COLOR_MUTED,
        )

    fig.tight_layout()
    _save_fig(fig, out_path)
    return fig, counts


def plot_papers_per_month(
    df: pd.DataFrame, out_path: Path | None = None
) -> tuple[plt.Figure, pd.Series]:
    """Line chart of monthly submission volume with a 6-month moving average."""
    monthly = (
        df.assign(month_start=df["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month_start")
        .size()
        .sort_index()
    )
    rolling = monthly.rolling(window=6, min_periods=1).mean()
    max_date = df["date"].max()
    is_partial_month = max_date.day < 25

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(monthly.index, monthly.values, color=COLOR_LIGHT, linewidth=1.4, label="Monthly count")
    ax.plot(rolling.index, rolling.values, color=COLOR_HIGHLIGHT, linewidth=2.2, label="6-month rolling average")

    if is_partial_month:
        ax.scatter(
            [monthly.index[-1]],
            [monthly.iloc[-1]],
            color=COLOR_ACCENT,
            zorder=5,
            s=36,
            label=f"Partial last month ({max_date.strftime('%Y-%m')}, through day {max_date.day})",
        )

    ax.set_title("Monthly cs.LG Submissions Over Time", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Submission month (first version)")
    ax.set_ylabel("Papers per month")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, out_path)
    return fig, monthly


def plot_top_categories(
    df: pd.DataFrame, top_n: int = 15, out_path: Path | None = None
) -> tuple[plt.Figure, pd.DataFrame]:
    """Horizontal bar chart of the top N arXiv categories across all tags."""
    cat_df = category_counts(df, top_n=top_n)
    plot_df = cat_df.iloc[::-1].reset_index(drop=True)

    colors = [
        COLOR_HIGHLIGHT if c == "cs.LG" else COLOR_MAIN
        for c in plot_df["category"]
    ]

    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    bars = ax.barh(plot_df["label"], plot_df["count"], color=colors, edgecolor="white", linewidth=0.5)

    max_val = plot_df["count"].max()
    for bar, count, pct in zip(bars, plot_df["count"], plot_df["share_pct"]):
        ax.text(
            count + max_val * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#1E293B",
        )

    ax.set_xlim(0, max_val * 1.28)
    ax.set_title(f"Top {top_n} arXiv Categories (All Assigned Tags)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Number of papers")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    fig.tight_layout()
    _save_fig(fig, out_path)
    return fig, cat_df


def plot_primary_and_crosslisting(
    df: pd.DataFrame, top_n: int = 10, out_path: Path | None = None
) -> tuple[plt.Figure, pd.DataFrame]:
    """Two-panel view of primary categories (with full names) and cross-listing multiplicity."""
    primary_counts = df["primary_category"].value_counts().head(top_n)
    primary_df = pd.DataFrame(
        {
            "category": primary_counts.index,
            "label": [format_category_label(c) for c in primary_counts.index],
            "count": primary_counts.values,
            "share_pct": (primary_counts.values / len(df) * 100.0).round(2),
        }
    )
    plot_df = primary_df.iloc[::-1].reset_index(drop=True)
    n_cats = df["n_categories"].value_counts().sort_index()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    colors = [COLOR_HIGHLIGHT if c == "cs.LG" else COLOR_MAIN for c in plot_df["category"]]
    bars1 = ax1.barh(plot_df["label"], plot_df["count"], color=colors)
    max1 = plot_df["count"].max()
    for bar, val, pct in zip(bars1, plot_df["count"], plot_df["share_pct"]):
        ax1.text(
            val + max1 * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} ({pct:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax1.set_xlim(0, max1 * 1.38)
    ax1.set_title(f"Top {top_n} Primary Categories", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of papers")
    ax1.tick_params(axis="y", labelsize=8.8)
    ax1.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)

    bars2 = ax2.bar(n_cats.index.astype(str), n_cats.values, color=COLOR_MUTED)
    max2 = n_cats.max()
    for bar, val in zip(bars2, n_cats.values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max2 * 0.015,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_ylim(0, max2 * 1.14)
    ax2.set_title("Categories Assigned per Paper", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Number of category tags")
    ax2.set_ylabel("Number of papers")
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax2)

    fig.tight_layout()
    _save_fig(fig, out_path)
    return fig, primary_df


def plot_date_field_comparison(
    df: pd.DataFrame, out_path: Path | None = None
) -> tuple[plt.Figure, dict[str, float]] | None:
    """Compare paper counts by first-version year vs update_date year (if available)."""
    if "update_date" not in df.columns:
        return None

    upd_year = pd.to_datetime(df["update_date"], errors="coerce").dt.year
    valid = upd_year.notna()
    shifted = int((upd_year[valid].astype(int) != df.loc[valid, "year"]).sum())
    shifted_pct = shifted / int(valid.sum()) * 100.0

    first_counts = df["year"].value_counts().sort_index()
    upd_counts = upd_year[valid].astype(int).value_counts().sort_index()
    years = sorted(set(first_counts.index) | set(upd_counts.index))
    first_vals = [int(first_counts.get(y, 0)) for y in years]
    upd_vals = [int(upd_counts.get(y, 0)) for y in years]

    x = np.arange(len(years))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.bar(x - width / 2, first_vals, width=width, color=COLOR_MAIN, label="First version (versions[0].created)")
    ax.bar(x + width / 2, upd_vals, width=width, color=COLOR_ACCENT, alpha=0.85, label="Last revision (update_date)")

    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_title(
        f"Year Shift: First Submission vs. update_date ({shifted:,} papers / {shifted_pct:.1f}% differ)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of papers")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, out_path)
    return fig, {"shifted_count": shifted, "shifted_pct": round(shifted_pct, 2)}
