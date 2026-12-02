"""Unit tests for src/experiment.py (synthetic corpus, no mlflow, no real data)."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import src.experiment as experiment

METRIC_NAMES = {
    "val_npmi", "val_diversity", "val_silhouette", "n_topics", "noise_share",
    "nmi_category", "val_gensim_npmi", "ari_category", "runtime_s",
}
TEST_METRIC_NAMES = {"test_npmi", "test_diversity", "test_gensim_npmi"}


def evaluate_run_like(texts, topics_words, labels, split, X=None, categories=None):
    """Deterministic scorer with the signature and prefixed keys of evaluate_run."""
    return {
        "n_topics": len(topics_words), "noise_share": 0.0,
        f"{split}_npmi": 0.5, f"{split}_diversity": 1.0, f"{split}_gensim_npmi": 0.4,
        "nmi_category": 0.7, "ari_category": 0.3,
    }


def _corpus() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    words_a = ["neural", "network", "layer", "gradient", "training"]
    words_b = ["graph", "node", "edge", "walk", "spectral"]
    rows = []
    for i in range(120):
        words = words_a if i % 2 == 0 else words_b
        split = "train" if i < 90 else ("val" if i < 105 else "test")
        rows.append({
            "id": f"1911.{i:05d}", "split": split,
            "clean_abstract": " ".join(rng.choice(words, size=12)),
            "primary_category": "cs.LG" if i % 2 == 0 else "stat.ML",
        })
    return pd.DataFrame(rows)


class _Predictor:
    def __init__(self):
        self.predict_calls = []

    def predict(self, texts):
        self.predict_calls.append(len(texts))
        return np.array([0 if "neural" in t or "network" in t else 1 for t in texts])


class _FakeRun:
    run_name = "stub_run_1"

    def __init__(self):
        self.artifacts = []
        self.metrics = {}
    
    def log_metrics(self, metrics):
        self.metrics = dict(metrics)

    def log_artifact(self, path):
        self.artifacts.append(Path(path).name)


class TestRunExperiment(unittest.TestCase):
    def setUp(self):
        self.df = _corpus()
        self.fit_calls = []
        self.predictor = _Predictor()
        self.fake_run = _FakeRun()

        def fit_fn(texts, k):
            self.fit_calls.append(list(texts))
            labels = np.array([0 if "neural" in t or "network" in t else 1 for t in texts])
            return {0: ["neural", "network"], 1: ["graph", "node"]}, labels, self.predictor

        self.fit_fn = fit_fn

        @contextmanager
        def fake_start_run(method, params, approach="baseline", **kw):
            self.logged = {"method": method, "params": params, "approach": approach}
            yield self.fake_run

        for p in (
            mock.patch.object(experiment, "load_with_splits", lambda **kw: self.df.copy()),
            mock.patch.object(experiment, "start_run", fake_start_run),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _run(self, tmp, **kw):
        kw.setdefault("evaluate_fn", evaluate_run_like)
        return experiment.run_experiment(
            "baseline_lda", "baseline", self.fit_fn, k=2, reports_dir=tmp, **kw
        )
    def test_fit_only_on_train_and_val_test_use_predictor(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
        train_texts = self.df.loc[self.df["split"] == "train", "clean_abstract"].tolist()
        self.assertEqual(self.fit_calls, [train_texts])  # one fit, train only
        self.assertEqual(self.predictor.predict_calls, [15, 15])  # val, then test

    def test_metric_names_and_test_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(tmp)
            self.assertEqual(set(res["metrics"]), METRIC_NAMES)
            res = self._run(tmp, report_test=True)
        self.assertEqual(set(res["metrics"]), METRIC_NAMES | TEST_METRIC_NAMES)
        self.assertEqual(res["metrics"]["val_npmi"], 0.5)  # prefix stripped and re-added
        self.assertEqual(self.logged["approach"], "baseline")

    def test_predictor_extra_metrics_are_logged(self):
        self.predictor.extra_metrics = {"train_dbcv": 0.5, "train_noise_share": None}
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
        self.assertEqual(self.fake_run.metrics["train_dbcv"], 0.5)
        self.assertNotIn("train_noise_share", self.fake_run.metrics)  # None is filtered

    def test_export_has_one_row_per_paper(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
            table = pd.read_csv(Path(tmp) / "topics_baseline_lda.csv", dtype={"id": str})
            keywords = json.loads((Path(tmp) / "topic_keywords_baseline_lda.json").read_text())
        self.assertEqual(list(table.columns), ["id", "topic_id", "split"])
        self.assertEqual(table["id"].tolist(), self.df["id"].tolist())
        self.assertEqual(set(table["split"]), {"train", "val", "test"})
        self.assertEqual(set(keywords), {"0", "1"})


if __name__ == "__main__":
    unittest.main()