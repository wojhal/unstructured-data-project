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
from src.models import TopicPredictor, fit_lda  # noqa: F401  (models.py must return 3 values)

METRIC_NAMES = {
    "val_npmi", "val_diversity", "val_silhouette", "n_topics",
    "noise_share", "nmi_category", "runtime_s",
}
TEST_METRIC_NAMES = {"test_npmi", "test_diversity"}


def _corpus() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    words_a = ["neural", "network", "layer", "gradient", "training"]
    words_b = ["graph", "node", "edge", "walk", "spectral"]
    rows = []
    for i in range(120):
        words = words_a if i % 2 == 0 else words_b
        text = " ".join(rng.choice(words, size=12))
        split = "train" if i < 90 else ("val" if i < 105 else "test")
        rows.append({
            "id": f"1911.{i:05d}", "split": split, "clean_abstract": text,
            "primary_category": "cs.LG" if i % 2 == 0 else "stat.ML",
        })
    return pd.DataFrame(rows)


class _Predictor:
    """Stub predictor: topic 0 if the text mentions 'neural', else topic 1."""

    def __init__(self):
        self.predict_calls = []

    def predict(self, texts):
        self.predict_calls.append(len(texts))
        return np.array([0 if "neural" in t or "network" in t else 1 for t in texts])


class _FakeRun:
    run_name = "stub_run_1"

    def __init__(self):
        self.metrics, self.artifacts = {}, []

    def log_metrics(self, metrics):
        self.metrics.update(metrics)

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
            return {0: ["neural", "network", "layer"], 1: ["graph", "node", "edge"]}, labels, self.predictor

        self.fit_fn = fit_fn

        @contextmanager
        def fake_start_run(method, params, approach="baseline", **kw):
            self.logged = {"method": method, "params": params, "approach": approach}
            yield self.fake_run

        patches = [
            mock.patch.object(experiment, "load_with_splits", lambda **kw: self.df.copy()),
            mock.patch.object(experiment, "start_run", fake_start_run),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _run(self, tmp, **kw):
        return experiment.run_experiment(
            "baseline_lda", "baseline", self.fit_fn, k=2, reports_dir=tmp, **kw
        )

    def test_fit_only_on_train_and_val_uses_predictor(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
        self.assertEqual(len(self.fit_calls), 1)
        train_texts = self.df.loc[self.df["split"] == "train", "clean_abstract"].tolist()
        self.assertEqual(self.fit_calls[0], train_texts)
        self.assertEqual(self.predictor.predict_calls, [15, 15])  # val, then test (export labels)

    def test_metric_names_and_test_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(tmp)
            self.assertEqual(set(res["metrics"]), METRIC_NAMES)
            res = self._run(tmp, report_test=True)
            self.assertEqual(set(res["metrics"]), METRIC_NAMES | TEST_METRIC_NAMES)
        self.assertEqual(self.logged["approach"], "baseline")
        self.assertEqual(res["run_name"], "stub_run_1")
        self.assertEqual(res["metrics"]["n_topics"], 2)

    def test_export_has_one_row_per_paper(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
            table = pd.read_csv(Path(tmp) / "topics_baseline_lda.csv", dtype={"id": str})
            keywords = json.loads((Path(tmp) / "topic_keywords_baseline_lda.json").read_text())
        self.assertEqual(list(table.columns), ["id", "topic_id", "split"])
        self.assertEqual(len(table), len(self.df))
        self.assertEqual(table["id"].tolist(), self.df["id"].tolist())
        self.assertEqual(set(table["split"]), {"train", "val", "test"})
        self.assertEqual(set(keywords), {"0", "1"})
        self.assertEqual(sorted(self.fake_run.artifacts),
                         ["topic_keywords_baseline_lda.json", "topics_baseline_lda.csv"])

    def test_no_export_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp, export=False)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(self.fake_run.artifacts, [])

    def test_fallback_scorer_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(tmp)
        m = res["metrics"]
        self.assertAlmostEqual(m["val_diversity"], 1.0)
        self.assertAlmostEqual(m["noise_share"], 0.0)
        self.assertAlmostEqual(m["nmi_category"], 1.0)  # topics match categories exactly
        self.assertTrue(np.isnan(m["val_silhouette"]))  # stub has no features()


if __name__ == "__main__":
    unittest.main()