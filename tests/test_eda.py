"""Unit tests for full-arXiv EDA aggregation helpers in src/eda.py."""

from __future__ import annotations

import unittest

import pandas as pd

from src.eda import (
    category_timeline,
    cogrowing_categories,
    cslg_within_cs_and_primary,
    format_category_label,
    full_arxiv_quality_table,
    ml_category_trends,
    top_cs_categories,
    yearly_field_totals,
)


def _tiny_counts_df() -> pd.DataFrame:
    """Small synthetic table matching reports/eda_full_counts.csv schema."""
    rows = [
        # Year 0 (missing date) - must be ignored by yearly aggregations
        (0, "__ALL__", "__ALL__", 5, 5, 1),
        (0, "cs.LG", "cs", 5, 5, 1),
        # 2017 (pre-cutoff)
        (2017, "__ALL__", "__ALL__", 20, 20, 1),
        (2017, "cs.LG", "cs", 4, 2, 0),
        (2017, "cs.CV", "cs", 6, 4, 0),
        (2017, "math.OC", "math", 10, 10, 1),
        (2017, "hep-th", "hep-th", 4, 4, 0),
        # 2018 (cutoff year)
        (2018, "__ALL__", "__ALL__", 30, 30, 0),
        (2018, "cs.LG", "cs", 10, 5, 0),
        (2018, "cs.AI", "cs", 6, 3, 0),
        (2018, "cs.CV", "cs", 8, 7, 0),
        (2018, "stat.ML", "stat", 6, 3, 0),
        (2018, "math.OC", "math", 10, 10, 0),
        (2018, "hep-th", "hep-th", 2, 2, 0),
        # 2025 (growth year)
        (2025, "__ALL__", "__ALL__", 80, 80, 1),
        (2025, "cs.LG", "cs", 40, 24, 1),
        (2025, "cs.AI", "cs", 36, 12, 0),
        (2025, "cs.CV", "cs", 20, 14, 0),
        (2025, "cs.CL", "cs", 15, 10, 0),
        (2025, "stat.ML", "stat", 6, 4, 0),
        (2025, "math.OC", "math", 14, 14, 0),
        (2025, "hep-th", "hep-th", 2, 2, 0),
    ]
    return pd.DataFrame(
        rows,
        columns=["year", "category", "field", "n_tagged", "n_primary", "n_empty_abstract"],
    )


class TestFullArxivEda(unittest.TestCase):
    def setUp(self) -> None:
        self.df = _tiny_counts_df()

    def test_format_category_label_known_and_fallback(self) -> None:
        self.assertEqual(format_category_label("cs.NA"), "cs.NA: Numerical Analysis")
        self.assertEqual(format_category_label("cs.CV"), "cs.CV: Computer Vision and Pattern Recognition")
        self.assertEqual(format_category_label("unknown.ZZ"), "unknown.ZZ")

    def test_yearly_field_totals_excludes_year0_and_groups_other(self) -> None:
        piv = yearly_field_totals(self.df, top_n_fields=2)
        self.assertNotIn(0, piv.index)
        self.assertEqual(list(piv.index), [2017, 2018, 2025])
        # Top 2 fields by total n_primary are cs (81) and math (34); stat + hep-th -> other
        self.assertEqual(list(piv.columns), ["cs", "math", "other"])
        self.assertEqual(int(piv.loc[2018, "cs"]), 15)
        self.assertEqual(int(piv.loc[2018, "math"]), 10)
        self.assertEqual(int(piv.loc[2018, "other"]), 5)  # stat (3) + hep-th (2)
        # Sum across fields equals __ALL__ total per year
        self.assertEqual(int(piv.loc[2025].sum()), 80)

    def test_ml_category_trends(self) -> None:
        ml = ml_category_trends(self.df)
        self.assertNotIn(0, ml.index)
        self.assertEqual(int(ml.loc[2018, "cs.LG"]), 10)
        self.assertEqual(int(ml.loc[2025, "cs.AI"]), 36)
        self.assertEqual(int(ml.loc[2017, "cs.CL"]), 0)

    def test_top_cs_categories_from_2018(self) -> None:
        top = top_cs_categories(self.df, min_year=2018, top_n=10)
        self.assertEqual(top.iloc[0]["category"], "cs.LG")
        self.assertEqual(int(top.iloc[0]["n_tagged"]), 50)  # 10 + 40 (excludes 2017 and year 0)
        self.assertEqual(top.iloc[0]["label"], "cs.LG: Machine Learning")
        self.assertNotIn("math.OC", top["category"].tolist())

    def test_category_timeline_and_kept_share(self) -> None:
        tl, summary = category_timeline(self.df, category="cs.LG", start_year=2018)
        self.assertEqual(list(tl["year"]), [2017, 2018, 2025])
        self.assertEqual(summary["total_all_years"], 54)
        self.assertEqual(summary["total_from_start"], 50)
        self.assertAlmostEqual(float(summary["kept_share_pct"]), 50 / 54 * 100.0, places=2)
        self.assertEqual(summary["empty_from_start"], 1)
        self.assertAlmostEqual(float(tl.loc[tl["year"] == 2025, "primary_share_pct"].iloc[0]), 60.0)

    def test_full_arxiv_quality_table(self) -> None:
        q = full_arxiv_quality_table(self.df, category="cs.LG", start_year=2018).set_index("slice")
        self.assertEqual(int(q.loc["Full arXiv (all years)", "papers"]), 130)
        self.assertEqual(int(q.loc["Full arXiv (all years)", "empty_abstracts"]), 2)
        self.assertEqual(int(q.loc["cs.LG (2018+)", "empty_abstracts"]), 1)

    def test_cslg_within_cs_and_primary(self) -> None:
        tbl = cslg_within_cs_and_primary(self.df, min_year=2017).set_index("year")
        # 2018: cs.LG primary = 5, cs primary = 5+3+7 = 15 -> 33.33%; primary/tagged = 5/10 = 50.0%
        self.assertAlmostEqual(float(tbl.loc[2018, "cslg_share_of_cs_primary_pct"]), 33.33, places=2)
        self.assertAlmostEqual(float(tbl.loc[2018, "cslg_primary_ratio_pct"]), 50.0, places=2)
        # 2025: cs.LG primary = 24, cs primary = 24+12+14+10 = 60 -> 40.0%; primary/tagged = 24/40 = 60.0%
        self.assertAlmostEqual(float(tbl.loc[2025, "cslg_share_of_cs_primary_pct"]), 40.0, places=2)
        self.assertAlmostEqual(float(tbl.loc[2025, "cslg_primary_ratio_pct"]), 60.0, places=2)

    def test_cogrowing_categories(self) -> None:
        cg = cogrowing_categories(
            self.df, start_year=2018, end_year=2025, min_start=5, min_end=15, top_n=5
        )
        # cs.AI: 6 -> 36 (6.0x), cs.LG: 10 -> 40 (4.0x), cs.CV: 8 -> 20 (2.5x)
        self.assertEqual(cg.iloc[0]["category"], "cs.AI")
        self.assertAlmostEqual(float(cg.iloc[0]["growth_multiple"]), 6.0, places=2)
        self.assertEqual(cg.iloc[1]["category"], "cs.LG")
        self.assertAlmostEqual(float(cg.iloc[1]["growth_multiple"]), 4.0, places=2)


if __name__ == "__main__":
    unittest.main()
