"""Unit tests for topic trend analysis and plotting (src/viz.py)."""

from __future__ import annotations

import contextlib
import inspect
import io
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
    export_topic_counts_per_year,
    export_trend_table,
    load_corpus_with_topics,
    load_topic_keywords,
    plot_quarterly_counts,
    plot_rising_falling_bar,
    plot_yearly_share_trends,
    rising_falling,
    topic_trends,
)


def _synthetic_corpus() -> pd.DataFrame:
    """Small deterministic corpus with one rising, one falling, one emerging, and noise."""
    rows = []
    # Early period (2019-2021): topic 0 dominates (70%), topic 1 small (30%), topic 2 absent
    for year in (2018, 2019, 2020, 2021):
        for month in (2, 5, 8, 11):
            for i in range(7):
                rows.append({"id": f"{year}-{month}-a{i}", "date": f"{year}-{month:02d}-10", "topic": 0})
            for i in range(3):
                rows.append({"id": f"{year}-{month}-b{i}", "date": f"{year}-{month:02d}-15", "topic": 1})
            rows.append({"id": f"{year}-{month}-n", "date": f"{year}-{month:02d}-20", "topic": -1})

    # Transition year (2022)
    for month in (2, 5, 8, 11):
        for i in range(5):
            rows.append({"id": f"2022-{month}-a{i}", "date": f"2022-{month:02d}-10", "topic": 0})
        for i in range(5):
            rows.append({"id": f"2022-{month}-b{i}", "date": f"2022-{month:02d}-15", "topic": 1})

    # Late period (2023-2025): topic 1 rises (60%), topic 2 emerges (20%), topic 0 falls (20%)
    for year in (2023, 2024, 2025):
        for month in (2, 5, 8, 11):
            for i in range(2):
                rows.append({"id": f"{year}-{month}-a{i}", "date": f"{year}-{month:02d}-10", "topic": 0})
            for i in range(6):
                rows.append({"id": f"{year}-{month}-b{i}", "date": f"{year}-{month:02d}-15", "topic": 1})
            for i in range(2):
                rows.append({"id": f"{year}-{month}-c{i}", "date": f"{year}-{month:02d}-18", "topic": 2})

    # Partial trailing year + partial trailing quarter (through Oct 10, 2026)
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

    def test_default_min_topic_docs_matches_cli(self) -> None:
        default_val = inspect.signature(topic_trends).parameters["min_topic_docs"].default
        self.assertEqual(default_val, 50)
        # Topic 2 has only 32 docs in the synthetic corpus, so default min_topic_docs=50 filters it out
        res = topic_trends(self.df, topic_col="topic", freq="Q", topic_labels=self.labels)
        self.assertNotIn(2, res["growth_table"]["topic_id"].tolist())
        self.assertIn(0, res["growth_table"]["topic_id"].tolist())
        self.assertIn(1, res["growth_table"]["topic_id"].tolist())

    def test_yearly_shares_and_noise_exclusion(self) -> None:
        res = topic_trends(self.df, topic_col="topic", freq="Q", topic_labels=self.labels, min_topic_docs=1)

        self.assertNotIn(-1, res["yearly_share"].columns)
        for val in res["yearly_share"].sum(axis=1):
            self.assertAlmostEqual(float(val), 100.0, places=5)

        self.assertEqual(res["noise_summary"]["noise_docs"], 16)
        self.assertEqual(res["meta"]["n_topics"], 3)

    def test_partial_trailing_quarter_and_year_dropped(self) -> None:
        res = topic_trends(
            self.df,
            topic_col="topic",
            freq="Q",
            min_topic_docs=1,
            drop_partial_quarter=True,
            drop_partial_year=True,
        )
        self.assertEqual(res["meta"]["dropped_partial_quarter"], "2026Q4")
        self.assertEqual(res["meta"]["dropped_partial_year"], 2026)
        self.assertNotIn("2026Q4", res["quarterly_counts"].index)
        self.assertIn("2026Q3", res["quarterly_counts"].index)
        self.assertNotIn(2026, res["yearly_share"].index)
        self.assertIn(2025, res["yearly_share"].index)

    def test_rising_falling_standalone_and_growth_math(self) -> None:
        gt = rising_falling(
            self.df,
            topic_col="topic",
            period_a=(2019, 2021),
            period_b=(2023, 2025),
            topic_labels=self.labels,
        ).set_index("topic_id")

        self.assertAlmostEqual(gt.loc[1, "early_share_pct"], 30.0, places=2)
        self.assertAlmostEqual(gt.loc[1, "late_share_pct"], 60.0, places=2)
        self.assertAlmostEqual(gt.loc[1, "share_change_pp"], 30.0, places=2)
        self.assertAlmostEqual(gt.loc[1, "relative_growth_pct"], 100.0, places=1)
        self.assertEqual(gt.loc[1, "direction"], "rising")

        self.assertAlmostEqual(gt.loc[0, "share_change_pp"], -50.0, places=2)
        self.assertEqual(gt.loc[0, "direction"], "falling")

        self.assertAlmostEqual(gt.loc[2, "share_change_pp"], 20.0, places=2)
        self.assertTrue(np.isnan(gt.loc[2, "relative_growth_pct"]))

    def test_primary_category_top8_standin_on_real_sample(self) -> None:
        sample_path = Path("data/sample/arxiv_cs_lg_sample_5k.parquet")
        if not sample_path.exists():
            self.skipTest("5k sample parquet not present")

        sample = pd.read_parquet(sample_path)
        top8 = sample["primary_category"].value_counts().head(8).index.tolist()
        sub = sample[sample["primary_category"].isin(top8)].copy()

        res = topic_trends(sub, topic_col="primary_category", freq="Q")
        rf = rising_falling(sub, topic_col="primary_category", period_a=(2019, 2021), period_b=(2023, 2025))

        self.assertEqual(res["meta"]["n_topics"], 8)
        self.assertEqual(res["meta"]["dropped_partial_quarter"], "2026Q4")
        self.assertEqual(res["meta"]["dropped_partial_year"], 2026)
        self.assertNotIn(2026, res["yearly_share"].index)
        self.assertEqual(len(rf), 8)
        self.assertTrue(rf["share_change_pp"].is_monotonic_decreasing)
        for val in res["yearly_share"].sum(axis=1):
            self.assertAlmostEqual(float(val), 100.0, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            q_png = Path(tmp) / "primary_q.png"
            y_png = Path(tmp) / "primary_y.png"
            f1 = plot_quarterly_counts(res, top_k=8, out_path=q_png)
            f2 = plot_yearly_share_trends(res, top_n=4, out_path=y_png)
            plt.close(f1)
            plt.close(f2)
            self.assertTrue(q_png.exists() and q_png.stat().st_size > 0)
            self.assertTrue(y_png.exists() and y_png.stat().st_size > 0)

    def test_missing_date_fails_loudly(self) -> None:
        bad = self.df.drop(columns=["date"])
        with self.assertRaises(ValueError):
            topic_trends(bad, topic_col="topic")

    def test_plots_and_exports_create_files(self) -> None:
        res = topic_trends(
            self.df,
            topic_col="topic",
            freq="Q",
            topic_labels=self.labels,
            min_topic_docs=1,
            drop_partial_year=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            q_png = tmp_dir / "q.png"
            y_png = tmp_dir / "y.png"
            csv_path = tmp_dir / "summary.csv"
            tex_path = tmp_dir / "summary.tex"

            fig1 = plot_quarterly_counts(res, top_k=3, out_path=q_png)
            fig2 = plot_yearly_share_trends(res, top_n=2, out_path=y_png)
            b_png = tmp_dir / "bar.png"
            fig3 = plot_rising_falling_bar(res, top_n=2, out_path=b_png)
            tick_labels = [t.get_text() for t in fig2.axes[0].get_xticklabels()]
            self.assertTrue(any("2026" in lbl and "10 Oct" in lbl for lbl in tick_labels))
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)
            export_trend_table(res, csv_path=csv_path, tex_path=tex_path, top_n=2)
            counts_csv = tmp_dir / "counts_per_year.csv"
            counts_df = export_topic_counts_per_year(
                self.df, topic_col="topic", topic_labels=self.labels, csv_path=counts_csv
            )
            self.assertIn("2026_partial", counts_df.columns)
            self.assertEqual(int(counts_df["total"].sum()), len(self.df))
            self.assertEqual(counts_df.iloc[-1]["label"], "Noise (-1)")

            for f in (q_png, y_png, b_png, csv_path, tex_path, counts_csv):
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
            res = topic_trends(merged, topic_labels=kw, min_topic_docs=1)

            self.assertEqual(res["labels"][0], "T0: sgd, convex, bounds")
            self.assertEqual(res["labels"][1], "LLMs")
            self.assertEqual(res["meta"]["n_active_docs"], len(self.df) - 16)

    def test_load_corpus_with_topics_coverage_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            corpus_p = tmp_dir / "corpus.parquet"
            self.df[["id", "date"]].to_parquet(corpus_p, index=False)

            # Case 1: fewer than 95% of topic rows match corpus IDs
            low_match = self.df[["id", "topic"]].rename(columns={"topic": "topic_id"}).copy()
            low_match.loc[:40, "id"] = "missing-id-" + low_match.loc[:40, "id"]
            low_p = tmp_dir / "low_match.csv"
            low_match.to_csv(low_p, index=False)

            buf_low = io.StringIO()
            with contextlib.redirect_stdout(buf_low):
                load_corpus_with_topics(low_p, corpus_path=corpus_p)
            out_low = buf_low.getvalue()
            self.assertIn("Matched", out_low)
            self.assertIn("WARNING", out_low)
            self.assertIn("< 95%", out_low)

            # Case 2: train-only topics file (when split column exists)
            train_only = self.df[["id", "topic"]].rename(columns={"topic": "topic_id"}).copy()
            train_only["split"] = "train"
            train_p = tmp_dir / "train_only.csv"
            train_only.to_csv(train_p, index=False)

            buf_train = io.StringIO()
            with contextlib.redirect_stdout(buf_train):
                load_corpus_with_topics(train_p, corpus_path=corpus_p)
            out_train = buf_train.getvalue()
            self.assertIn("WARNING", out_train)
            self.assertIn("train", out_train)


if __name__ == "__main__":
    unittest.main()
