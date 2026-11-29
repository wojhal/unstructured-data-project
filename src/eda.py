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
    "cs.NA": "Numerical Analysis",
    "cs.NI": "Networking and Internet Architecture",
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


# ---------------------------------------------------------------------------
# Full-arXiv EDA helpers (T6 / notebooks/00_full_arxiv_EDA.ipynb)
# ---------------------------------------------------------------------------

FULL_ARXIV_ALL_LABELS = {"__ALL__", "_ALL_"}
PARTIAL_2026_NOTE = (
    "Note: 2026 is a partial year (data to 15 Oct 2026); do not read 2026 levels as a full-year decline."
)

FIELD_LABELS: dict[str, str] = {
    "cs": "Computer Science (cs)",
    "math": "Mathematics (math)",
    "cond-mat": "Condensed Matter (cond-mat)",
    "astro-ph": "Astrophysics (astro-ph)",
    "physics": "Physics (physics)",
    "hep-ph": "High Energy Physics - Phenom.",
    "quant-ph": "Quantum Physics (quant-ph)",
    "hep-th": "High Energy Physics - Theory",
    "eess": "Electrical Eng. & Systems (eess)",
    "stat": "Statistics (stat)",
    "other": "Other fields",
}

FIELD_COLORS: list[str] = [
    "#1D4ED8",  # cs
    "#0EA5E9",  # math
    "#10B981",  # cond-mat
    "#F59E0B",  # astro-ph
    "#8B5CF6",  # physics
    "#EC4899",  # hep-ph
    "#14B8A6",  # quant-ph
    "#94A3B8",  # other
]

ML_LINE_COLORS: dict[str, str] = {
    "cs.LG": "#1D4ED8",
    "cs.AI": "#D97706",
    "cs.CV": "#059669",
    "cs.CL": "#DC2626",
    "stat.ML": "#7C3AED",
}


def load_full_arxiv_counts(
    csv_path: str | Path = Path("reports/eda_full_counts.csv"),
) -> pd.DataFrame:
    """Load pre-aggregated per-(year, category) counts over the full arXiv snapshot."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Full-arXiv counts CSV not found: {path}. "
            "Run `python -m src.eda_full` or pull reports/eda_full_counts.csv."
        )
    df = pd.read_csv(path)
    required = {"year", "category", "field", "n_tagged", "n_primary", "n_empty_abstract"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns in {path}: {sorted(missing)}")
    df = df.copy()
    for col in ("year", "n_tagged", "n_primary", "n_empty_abstract"):
        df[col] = df[col].astype(int)
    return df


def _non_total_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["year"] > 0) & (~df["category"].isin(FULL_ARXIV_ALL_LABELS))].copy()


def yearly_field_totals(
    df: pd.DataFrame, top_n_fields: int = 7
) -> pd.DataFrame:
    """Sum `n_primary` per (year, field), excluding year 0 and __ALL__, grouping small fields into 'other'."""
    cats = _non_total_rows(df)
    if cats.empty:
        return pd.DataFrame()

    field_rank = (
        cats.groupby("field")["n_primary"].sum().sort_values(ascending=False)
    )
    keep = field_rank.head(top_n_fields).index.tolist()
    cats["field_group"] = np.where(cats["field"].isin(keep), cats["field"], "other")

    piv = (
        cats.pivot_table(
            index="year",
            columns="field_group",
            values="n_primary",
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )
    cols = [c for c in keep if c in piv.columns]
    if "other" in piv.columns:
        cols.append("other")
    return piv[cols]


def ml_category_trends(
    df: pd.DataFrame,
    categories: tuple[str, ...] = ("cs.LG", "cs.AI", "cs.CV", "cs.CL", "stat.ML"),
) -> pd.DataFrame:
    """Yearly `n_tagged` counts for selected ML-related arXiv categories (excluding year 0)."""
    cats = _non_total_rows(df)
    sub = cats[cats["category"].isin(categories)]
    piv = (
        sub.pivot_table(
            index="year",
            columns="category",
            values="n_tagged",
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )
    for c in categories:
        if c not in piv.columns:
            piv[c] = 0
    return piv[list(categories)]


def top_cs_categories(
    df: pd.DataFrame, min_year: int = 2018, top_n: int = 15
) -> pd.DataFrame:
    """Top N cs.* categories from `min_year` onward ranked by `n_tagged`, with full taxonomy labels."""
    cats = _non_total_rows(df)
    sub = cats[(cats["field"] == "cs") & (cats["year"] >= min_year)]
    agg = (
        sub.groupby("category", as_index=False)[["n_tagged", "n_primary", "n_empty_abstract"]]
        .sum()
        .sort_values("n_tagged", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    agg["label"] = agg["category"].map(format_category_label)
    agg["primary_share_pct"] = (agg["n_primary"] / agg["n_tagged"] * 100.0).round(1)
    return agg[["category", "label", "n_tagged", "n_primary", "primary_share_pct", "n_empty_abstract"]]


def category_timeline(
    df: pd.DataFrame, category: str = "cs.LG", start_year: int = 2018
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Per-year volume, empty-abstract share, primary share, and YoY growth for one category."""
    cats = _non_total_rows(df)
    sub = (
        cats[cats["category"] == category]
        .groupby("year", as_index=False)[["n_tagged", "n_primary", "n_empty_abstract"]]
        .sum()
        .sort_values("year")
        .reset_index(drop=True)
    )
    sub["empty_share_pct"] = np.where(
        sub["n_tagged"] > 0, sub["n_empty_abstract"] / sub["n_tagged"] * 100.0, 0.0
    )
    sub["primary_share_pct"] = np.where(
        sub["n_tagged"] > 0, sub["n_primary"] / sub["n_tagged"] * 100.0, 0.0
    )
    sub["yoy_abs"] = sub["n_tagged"].diff()
    sub["yoy_pct"] = sub["n_tagged"].pct_change() * 100.0

    total_all = int(sub["n_tagged"].sum())
    from_start = sub[sub["year"] >= start_year]
    total_start = int(from_start["n_tagged"].sum())
    empty_all = int(sub["n_empty_abstract"].sum())
    empty_start = int(from_start["n_empty_abstract"].sum())

    summary: dict[str, float | int] = {
        "category": category,
        "start_year": start_year,
        "total_all_years": total_all,
        "total_from_start": total_start,
        "kept_share_pct": round((total_start / total_all * 100.0) if total_all else 0.0, 2),
        "dropped_pre_start": total_all - total_start,
        "empty_all": empty_all,
        "empty_from_start": empty_start,
        "empty_share_all_pct": round((empty_all / total_all * 100.0) if total_all else 0.0, 4),
        "empty_share_from_start_pct": round(
            (empty_start / total_start * 100.0) if total_start else 0.0, 4
        ),
    }
    return sub, summary


def full_arxiv_quality_table(
    df: pd.DataFrame, category: str = "cs.LG", start_year: int = 2018
) -> pd.DataFrame:
    """Compare empty-abstract (< 20 chars) rates across full arXiv, all cs.LG, and cs.LG 2018+."""
    all_rows = df[(df["year"] > 0) & (df["category"].isin(FULL_ARXIV_ALL_LABELS))]
    all_n = int(all_rows["n_primary"].sum())
    all_empty = int(all_rows["n_empty_abstract"].sum())

    _, cat_sum = category_timeline(df, category=category, start_year=start_year)
    rows = [
        ("Full arXiv (all years)", all_n, all_empty, round(all_empty / all_n * 100.0, 4) if all_n else 0.0),
        (f"{category} (all years)", int(cat_sum["total_all_years"]), int(cat_sum["empty_all"]), float(cat_sum["empty_share_all_pct"])),
        (f"{category} ({start_year}+)", int(cat_sum["total_from_start"]), int(cat_sum["empty_from_start"]), float(cat_sum["empty_share_from_start_pct"])),
    ]
    return pd.DataFrame(rows, columns=["slice", "papers", "empty_abstracts", "empty_share_pct"])


def cslg_within_cs_and_primary(
    df: pd.DataFrame, min_year: int = 2012
) -> pd.DataFrame:
    """Yearly cs.LG share of primary cs papers and cs.LG primary-vs-cross-listed ratio."""
    cats = _non_total_rows(df)
    cs_primary = (
        cats[cats["field"] == "cs"]
        .groupby("year")["n_primary"]
        .sum()
        .rename("cs_primary_total")
    )
    lg = (
        cats[cats["category"] == "cs.LG"]
        .groupby("year")[["n_tagged", "n_primary"]]
        .sum()
        .rename(columns={"n_tagged": "cslg_tagged", "n_primary": "cslg_primary"})
    )
    out = lg.join(cs_primary, how="inner").sort_index()
    out = out[out.index >= min_year].copy()
    out["cslg_share_of_cs_primary_pct"] = (
        out["cslg_primary"] / out["cs_primary_total"] * 100.0
    ).round(2)
    out["cslg_primary_ratio_pct"] = (
        out["cslg_primary"] / out["cslg_tagged"] * 100.0
    ).round(2)
    return out.reset_index()


def cogrowing_categories(
    df: pd.DataFrame,
    start_year: int = 2018,
    end_year: int = 2025,
    min_start: int = 200,
    min_end: int = 2000,
    top_n: int = 12,
) -> pd.DataFrame:
    """Rank substantial arXiv categories by `n_tagged` growth multiple from `start_year` to `end_year`."""
    cats = _non_total_rows(df)
    c_start = cats[cats["year"] == start_year].groupby("category")["n_tagged"].sum()
    c_end = cats[cats["year"] == end_year].groupby("category")["n_tagged"].sum()

    tbl = pd.DataFrame({"start_count": c_start, "end_count": c_end}).dropna()
    tbl = tbl[(tbl["start_count"] >= min_start) & (tbl["end_count"] >= min_end)].copy()
    tbl["start_count"] = tbl["start_count"].astype(int)
    tbl["end_count"] = tbl["end_count"].astype(int)
    tbl["growth_multiple"] = (tbl["end_count"] / tbl["start_count"]).round(2)
    tbl["abs_gain"] = tbl["end_count"] - tbl["start_count"]
    tbl = tbl.sort_values("growth_multiple", ascending=False).head(top_n).reset_index()
    tbl["label"] = tbl["category"].map(format_category_label)
    return tbl[["category", "label", "start_count", "end_count", "growth_multiple", "abs_gain"]]


def plot_full_arxiv_volume_and_ml(
    field_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    ml_start_year: int = 2008,
    out_path: Path | None = None,
) -> plt.Figure:
    """Two-panel figure: all arXiv papers stacked by field + growth of ML categories."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    years = field_df.index.to_numpy()
    bottom = np.zeros(len(years), dtype=float)
    for i, col in enumerate(field_df.columns):
        vals = field_df[col].to_numpy(dtype=float)
        ax1.bar(
            years,
            vals,
            bottom=bottom,
            width=0.82,
            color=FIELD_COLORS[i % len(FIELD_COLORS)],
            label=FIELD_LABELS.get(col, col),
        )
        bottom += vals

    ax1.set_title("All arXiv Papers per Year by Primary Field", fontsize=11.5, fontweight="bold", pad=8)
    ax1.set_xlabel("First submission year")
    ax1.set_ylabel("Number of papers (counted once via n_primary)")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax1)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.0)

    ml_sub = ml_df[ml_df.index >= ml_start_year]
    for col in ml_sub.columns:
        lw = 2.6 if col == "cs.LG" else 1.8
        ax2.plot(
            ml_sub.index.to_numpy(),
            ml_sub[col].to_numpy(),
            linewidth=lw,
            marker="o" if col == "cs.LG" else None,
            markersize=3.5,
            color=ML_LINE_COLORS.get(col, COLOR_MUTED),
            label=format_category_label(col),
        )

    ax2.axvline(2018, color=COLOR_MUTED, linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(2018.15, ml_sub.to_numpy().max() * 0.94, "2018", fontsize=8.5, color=COLOR_MUTED)
    ax2.set_title(f"Growth of ML-Related Categories ({ml_start_year}-2026)", fontsize=11.5, fontweight="bold", pad=8)
    ax2.set_xlabel("First submission year")
    ax2.set_ylabel("Papers tagged (n_tagged)")
    ax2.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax2)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.0)

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.text(0.01, 0.005, PARTIAL_2026_NOTE, fontsize=8.5, color=COLOR_MUTED)
    _save_fig(fig, out_path)
    return fig


def plot_full_top_cs_categories(
    top_cs_df: pd.DataFrame,
    min_year: int = 2018,
    out_path: Path | None = None,
) -> plt.Figure:
    """Horizontal bar chart of top cs.* categories from `min_year` onward, highlighting cs.LG."""
    plot_df = top_cs_df.iloc[::-1].reset_index(drop=True)
    colors = [COLOR_HIGHLIGHT if c == "cs.LG" else COLOR_MAIN for c in plot_df["category"]]

    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    bars = ax.barh(plot_df["label"], plot_df["n_tagged"], color=colors, edgecolor="white", linewidth=0.5)

    max_val = plot_df["n_tagged"].max()
    for bar, val in zip(bars, plot_df["n_tagged"]):
        ax.text(
            val + max_val * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#1E293B",
        )

    ax.set_xlim(0, max_val * 1.18)
    ax.set_title(
        f"Top {len(plot_df)} Computer Science (cs.*) Categories ({min_year}-2026, by n_tagged)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Number of tagged papers (papers with multiple tags appear in each)")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.text(0.01, 0.005, PARTIAL_2026_NOTE, fontsize=8.5, color=COLOR_MUTED)
    _save_fig(fig, out_path)
    return fig


def plot_full_cslg_timeline(
    lg_df: pd.DataFrame,
    lg_summary: dict[str, float | int],
    start_year: int = 2018,
    out_path: Path | None = None,
) -> plt.Figure:
    """Two-panel cs.LG timeline: annual volume with 2018 cutoff + empty-abstract share."""
    years = lg_df["year"].to_numpy()
    counts = lg_df["n_tagged"].to_numpy()
    empty_pct = lg_df["empty_share_pct"].to_numpy()
    last_year = int(years.max())

    bar_colors = [
        COLOR_LIGHT if yr == last_year else (COLOR_MAIN if yr >= start_year else "#CBD5E1")
        for yr in years
    ]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.6, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]}
    )

    bars = ax1.bar(years, counts, color=bar_colors, edgecolor="white", linewidth=0.5)
    if last_year >= start_year:
        bars[-1].set_hatch("//")
        bars[-1].set_edgecolor(COLOR_HIGHLIGHT)

    ax1.axvline(start_year - 0.5, color="#DC2626", linestyle="--", linewidth=1.6)
    ax1.text(
        start_year - 0.25,
        counts.max() * 0.92,
        f"{start_year}+ keeps {lg_summary['kept_share_pct']:.2f}% of all cs.LG\n"
        f"({lg_summary['total_from_start']:,} / {lg_summary['total_all_years']:,})",
        fontsize=9.0,
        color="#991B1B",
        va="top",
    )
    ax1.set_title("cs.LG Volume and Abstract Completeness Across All Years", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Papers tagged cs.LG")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_axes(ax1)

    ax2.plot(years, empty_pct, color=COLOR_ACCENT, marker="o", markersize=4, linewidth=1.6)
    ax2.axvline(start_year - 0.5, color="#DC2626", linestyle="--", linewidth=1.6)
    ax2.set_ylabel("Empty abstracts (%)")
    ax2.set_xlabel("First submission year")
    ax2.set_ylim(-0.002, max(0.02, float(empty_pct.max()) * 1.6))
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f%%"))
    _style_axes(ax2)

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.text(0.01, 0.005, PARTIAL_2026_NOTE, fontsize=8.5, color=COLOR_MUTED)
    _save_fig(fig, out_path)
    return fig


def plot_full_cslg_share_and_primary(
    share_df: pd.DataFrame,
    out_path: Path | None = None,
) -> plt.Figure:
    """Two-panel diagnostic: cs.LG share of primary cs papers + cs.LG primary vs cross-listed share."""
    years = share_df["year"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    ax1.plot(years, share_df["cslg_share_of_cs_primary_pct"], color=COLOR_MAIN, marker="o", linewidth=2.2)
    ax1.axvline(2018, color=COLOR_MUTED, linestyle="--", linewidth=1.2)
    ax1.set_title("cs.LG Share of All Primary cs Papers", fontsize=11, fontweight="bold")
    ax1.set_xlabel("First submission year")
    ax1.set_ylabel("cs.LG primary / all cs primary (%)")
    ax1.set_ylim(0, max(25.0, float(share_df["cslg_share_of_cs_primary_pct"].max()) * 1.18))
    _style_axes(ax1)

    ax2.plot(years, share_df["cslg_primary_ratio_pct"], color="#059669", marker="o", linewidth=2.2)
    ax2.axhline(50.0, color=COLOR_MUTED, linestyle=":", linewidth=1.2, label="50% threshold")
    ax2.axvline(2018, color=COLOR_MUTED, linestyle="--", linewidth=1.2)
    ax2.set_title("cs.LG Primary vs. Cross-Listed Share", fontsize=11, fontweight="bold")
    ax2.set_xlabel("First submission year")
    ax2.set_ylabel("n_primary / n_tagged (%)")
    ax2.set_ylim(30, 68)
    _style_axes(ax2)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.text(0.01, 0.005, PARTIAL_2026_NOTE, fontsize=8.5, color=COLOR_MUTED)
    _save_fig(fig, out_path)
    return fig


def plot_full_inflection_and_cogrowth(
    lg_df: pd.DataFrame,
    cogrowth_df: pd.DataFrame,
    start_year: int = 2018,
    end_year: int = 2025,
    out_path: Path | None = None,
) -> plt.Figure:
    """Two-panel figure: cs.LG YoY % jump around 2018-2019 + fastest co-growing categories (2018->2025)."""
    yoy = lg_df[(lg_df["year"] >= 2014) & (lg_df["year"] <= end_year)].copy()
    plot_cg = cogrowth_df.iloc[::-1].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.4]}
    )

    bar_cols = [
        COLOR_ACCENT if yr in (2018, 2019) else COLOR_MAIN
        for yr in yoy["year"]
    ]
    bars1 = ax1.bar(yoy["year"].astype(str), yoy["yoy_pct"], color=bar_cols)
    max1 = float(yoy["yoy_pct"].max())
    for bar, val in zip(bars1, yoy["yoy_pct"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max1 * 0.018,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax1.set_ylim(0, max1 * 1.16)
    ax1.set_title(f"cs.LG Annual Growth Rate (2014-{end_year}, Complete Years)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("YoY growth in n_tagged (%)")
    ax1.tick_params(axis="x", rotation=45)
    _style_axes(ax1)

    cg_colors = [COLOR_HIGHLIGHT if c == "cs.LG" else "#0EA5E9" for c in plot_cg["category"]]
    bars2 = ax2.barh(plot_cg["label"], plot_cg["growth_multiple"], color=cg_colors)
    max2 = float(plot_cg["growth_multiple"].max())
    for bar, val in zip(bars2, plot_cg["growth_multiple"]):
        ax2.text(
            val + max2 * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}x",
            va="center",
            ha="left",
            fontsize=8.5,
        )
    ax2.set_xlim(0, max2 * 1.18)
    ax2.set_title(f"Fastest Co-Growing Categories ({start_year} to {end_year})", fontsize=11, fontweight="bold")
    ax2.set_xlabel(f"Growth multiple (n_tagged {end_year} / {start_year})")
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)

    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.text(
        0.01,
        0.005,
        f"Note: complete years up to {end_year} only; {PARTIAL_2026_NOTE.removeprefix('Note: ')}",
        fontsize=8.5,
        color=COLOR_MUTED,
    )
    _save_fig(fig, out_path)
    return fig

