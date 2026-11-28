"""Unit tests for topic trend analysis and plotting (src/viz.py)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.viz import (
    export_trend_table,
    load_corpus_with_topics,
    load_topic_keywords,
    plot_quarterly_counts,
    plot_yearly_share_trends,
    topic_trends,
)


def _synthetic_corpus() -> pd.DataFrame:
    """Small deterministic corpus with one rising, one falling, one emerging, and noise."""
    rows = []
    # Early period (2018-2020): topic 0 dominates (70%), topic 1 small (30%), topic 2 absent
    for year in (2018, 2019, 2020):
        for month in (2, 5, 8, 11):
            for i in range(7):
                rows.append({"id": f"{year}-{month}-a{i}", "date": f"{year}-{month:02d}-10", "topic": 0})
            for i in range(3):
                rows.append({"id": f"{year}-{month}-b{i}", "date": f"{year}-{month:02d}-15", "topic": 1})
            rows.append({"id": f"{year}-{month}-n", "date": f"{year}-{month:02d}-20", "topic": -1})

    # Middle years (2021-2023): gradual transition
    for year in (2021, 2022, 2023):
        for month in (2, 5, 8, 11):
            for i in range(5):
                rows.append({"id": f"{year}-{month}-a{i}", "date": f"{year}-{month:02d}-10", "topic": 0})
            for i in range(5):
                rows.append({"id": f"{year}-{month}-b{i}", "date": f"{year}-{month:02d}-15", "topic": 1})

    # Late period (2024-2026): topic 1 rises (60%), topic 2 emerges (20%), topic 0 falls (20%)
    # Include a partial trailing quarter in Oct 2026 (day 10)
    for year in (2024, 2025):
        for month in (2, 5, 8, 11):
            for i in range(2):
                rows.append({"id": f"{year}-{month}-a{i}", "date": f"{year}-{month:02d}-10", "topic": 0})
            for i in range(6):
                rows.append({"id": f"{year}-{month}-b{i}", "date": f"{year}-{month:02d}-15", "topic": 1})
            for i in range(2):
                rows.append({"id": f"{year}-{month}-c{i}", "date": f"{year}-{month:02d}-18", "topic": 2})

    for month in (2, 5, 8, 10):
        for i in range(2):
            rows.append({"id": f"2026-{month}-a{i}", "date": f"2026-{month:02d}-10", "topic": 0})
        for i in range(6):
            rows.append({"id": f"2026-{month}-b{i}", "date": f"2026-{month:02d}-10", "topic": 1})
        for i in range(2):
            rows.append({"id": f"2026-{month}-c{i}", "date": f"2026-{month:02d}-10", "topic": 2})

    return pd.DataFrame(rows)


class TestTopicTrends(unittest.TestCase):
    def setUp(self) -> None:
        self.df = _synthetic_corpus()
        self.labels = {0: "Classical Optimization", 1: "Foundation Models", 2: "Agentic Systems"}

    def test_yearly_shares_and_noise_exclusion(self) -> None:
        res = topic_trends(self.df, topic_labels=self.labels)

        # Noise (-1) excluded from topic columns and shares sum to 100% per year
        self.assertNotIn(-1, res["yearly_share"].columns)
        row_sums = res["yearly_share"].sum(axis=1)
        for val in row_sums:
            self.assertAlmostEqual(float(val), 100.0, places=5)

        self.assertEqual(res["noise_summary"]["noise_docs"], 12)
        self.assertEqual(res["meta"]["n_topics"], 3)

    def test_partial_trailing_quarter_dropped(self) -> None:
        res = topic_trends(self.df, drop_partial_quarter=True)
        self.assertEqual(res["meta"]["dropped_partial_quarter"], "2026Q4")
        self.assertNotIn("2026Q4", res["quarterly_counts"].index)
        self.assertIn("2026Q3", res["quarterly_counts"].index)

    def test_rising_and_falling_growth_math(self) -> None:
        res = topic_trends(self.df, topic_labels=self.labels)
        gt = res["growth_table"].set_index("topic_id")

        # Topic 1: 30% -> 60% (+30 pp, +100% relative)
        self.assertAlmostEqual(gt.loc[1, "early_share_pct"], 30.0, places=2)
        self.assertAlmostEqual(gt.loc[1, "late_share_pct"], 60.0, places=2)
        self.assertAlmostEqual(gt.loc[1, "share_change_pp"], 30.0, places=2)
        self.assertAlmostEqual(gt.loc[1, "relative_growth_pct"], 100.0, places=1)
        self.assertEqual(gt.loc[1, "direction"], "rising")

        # Topic 0: 70% -> 20% (-50 pp)
        self.assertAlmostEqual(gt.loc[0, "share_change_pp"], -50.0, places=2)
        self.assertEqual(gt.loc[0, "direction"], "falling")

        # Topic 2: 0% -> 20% (+20 pp, relative growth NaN without division error)
        self.assertAlmostEqual(gt.loc[2, "share_change_pp"], 20.0, places=2)
        self.assertTrue(np.isnan(gt.loc[2, "relative_growth_pct"]))

        self.assertEqual(int(res["rising"].iloc[0]["topic_id"]), 1)
        self.assertEqual(int(res["falling"].iloc[0]["topic_id"]), 0)

    def test_missing_date_fails_loudly(self) -> None:
        bad = self.df.drop(columns=["date"])
        with self.assertRaises(ValueError):
            topic_trends(bad)

    def test_plots_and_exports_create_files(self) -> None:
        res = topic_trends(self.df, topic_labels=self.labels)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            q_png = tmp_dir / "q.png"
            y_png = tmp_dir / "y.png"
            csv_path = tmp_dir / "summary.csv"
            tex_path = tmp_dir / "summary.tex"

            fig1 = plot_quarterly_counts(res, top_k=3, out_path=q_png)
            fig2 = plot_yearly_share_trends(res, top_n=2, out_path=y_png)
            plt.close(fig1)
            plt.close(fig2)
            export_trend_table(res, csv_path=csv_path, tex_path=tex_path, top_n=2)

            for f in (q_png, y_png, csv_path, tex_path):
                self.assertTrue(f.exists() and f.stat().st_size > 0, f"Missing/empty output: {f}")

    def test_load_and_merge_by_id_and_keywords_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            corpus_p = tmp_dir / "corpus.parquet"
            topics_p = tmp_dir / "topics.csv"
            kw_p = tmp_dir / "keywords.json"

            self.df[["id", "date"]].to_parquet(corpus_p, index=False)
            self.df[["id", "topic"]].rename(columns={"topic": "topic_id"}).to_csv(topics_p, index=False)
            kw_p.write_text(json.dumps({"0": ["sgd", "convex", "bounds"], "1": "LLMs"}), encoding="utf-8")

            merged = load_corpus_with_topics(topics_p, corpus_path=corpus_p)
            kw = load_topic_keywords(kw_p)
            res = topic_trends(merged, topic_labels=kw)

            self.assertEqual(res["labels"][0], "T0: sgd, convex, bounds")
            self.assertEqual(res["labels"][1], "LLMs")
            self.assertEqual(res["meta"]["n_active_docs"], len(self.df) - 12)


if __name__ == "__main__":
    unittest.main()
