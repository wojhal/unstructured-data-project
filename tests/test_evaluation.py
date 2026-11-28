import unittest
import numpy as np

from src.evaluation import (
    compute_npmi_coherence,
    silhouette_sampled,
    compute_gensim_npmi,
    compute_topic_diversity,
    compute_noise_percentage,
    compute_nmi,
    compute_ari,
    evaluate_run
)


class TestEvaluation(unittest.TestCase):

    # T4 v1

    def test_npmi(self):
        texts = [
            "neural network learning",
            "neural network model",
            "graph node edges",
            "graph node model"
        ]

        topics_words = {
            0: ["neural", "network"],
            1: ["graph", "node"]
        }

        mean_npmi, scores = compute_npmi_coherence(
            texts, topics_words
        )

        self.assertAlmostEqual(mean_npmi, 1.0)
        self.assertAlmostEqual(scores[0], 1.0)
        self.assertAlmostEqual(scores[1], 1.0)

    def test_silhouette(self):
        X = np.array([
            [0, 0],
            [0, 1],
            [10, 10],
            [10, 11],
            [100, 100]
        ])

        labels = np.array([0, 0, 1, 1, -1])

        score = silhouette_sampled(X, labels)

        self.assertGreater(score, 0.9)

        score_without_noise = silhouette_sampled(
            X[:4], labels[:4]
        )

        self.assertAlmostEqual(score, score_without_noise)

    def test_single_cluster(self):
        X = np.array([
            [0, 0],
            [0, 1],
            [10, 10]
        ])

        labels = np.array([0, 0, -1])

        score = silhouette_sampled(X, labels)

        self.assertTrue(np.isnan(score))

    # T4 v2

    def test_gensim_npmi(self):
        texts = [
            "neural network learning",
            "neural network model",
            "graph node edges",
            "graph node model"
        ]

        topics_words = {
            0: ["neural", "network"],
            1: ["graph", "node"]
        }

        mean_score, scores = compute_gensim_npmi(
            texts, topics_words
        )

        self.assertAlmostEqual(mean_score, 1.0, places=6)
        self.assertAlmostEqual(scores[0], 1.0, places=6)
        self.assertAlmostEqual(scores[1], 1.0, places=6)

    def test_topic_diversity(self):
        topics_words = {
            0: ["neural", "network", "learning"],
            1: ["graph", "network", "node"]
        }

        score = compute_topic_diversity(topics_words)

        self.assertAlmostEqual(score, 5 / 6)

    def test_noise_percentage(self):
        labels = [0, 0, 1, -1, -1]

        score = compute_noise_percentage(labels)

        self.assertAlmostEqual(score, 40.0)

    def test_nmi(self):
        true_labels = [0, 0, 1, 1]
        predicted_labels = [1, 1, 0, 0]

        score = compute_nmi(
            true_labels, predicted_labels
        )

        self.assertAlmostEqual(score, 1.0)

    def test_ari(self):
        true_labels = [0, 0, 1, 1]
        predicted_labels = [1, 1, 0, 0]

        score = compute_ari(
            true_labels, predicted_labels
        )

        self.assertAlmostEqual(score, 1.0)

    # T4 v2 - evaluate_run tests

    def test_evaluate_run_full(self):
        texts = [
            "neural network learning",
            "neural network model",
            "graph node edges",
            "graph node model",
            "unrelated document"
        ]

        topics_words = {
            0: ["neural", "network"],
            1: ["graph", "node"]
        }

        labels = [0, 0, 1, 1, -1]

        X = np.array([
            [0, 0],
            [0, 1],
            [10, 10],
            [10, 11],
            [100, 100]
        ])

        categories = [
            "cs.LG",
            "cs.LG",
            "cs.AI",
            "cs.AI",
            "cs.CV"
        ]

        results = evaluate_run(
            texts,
            topics_words,
            labels,
            split="val",
            X=X,
            categories=categories
        )

        self.assertEqual(results["n_topics"], 2)

        self.assertAlmostEqual(
            results["noise_share"], 0.2
        )

        self.assertAlmostEqual(
            results["val_diversity"], 1.0
        )

        self.assertAlmostEqual(
            results["val_npmi"], 1.0, places=6
        )

        self.assertAlmostEqual(
            results["val_gensim_npmi"], 1.0, places=6
        )

        self.assertGreater(
            results["val_silhouette"], 0.9
        )

        self.assertAlmostEqual(
            results["nmi_category"], 1.0
        )

        self.assertAlmostEqual(
            results["ari_category"], 1.0
        )

    def test_evaluate_run_without_optional_arguments(self):
        texts = [
            "neural network learning",
            "neural network model",
            "graph node edges",
            "graph node model"
        ]

        topics_words = {
            0: ["neural", "network"],
            1: ["graph", "node"]
        }

        labels = [0, 0, 1, 1]

        results = evaluate_run(
            texts, topics_words, labels, split="val"
        )

        self.assertIn("val_npmi", results)
        self.assertIn("val_gensim_npmi", results)
        self.assertIn("val_diversity", results)

        self.assertNotIn("val_silhouette", results)
        self.assertNotIn("nmi_category", results)
        self.assertNotIn("ari_category", results)

    def test_evaluate_run_noise_share(self):
        texts = [
            "neural network learning",
            "neural network model",
            "graph node edges",
            "unrelated document",
            "another document"
        ]

        topics_words = {
            0: ["neural", "network"],
            1: ["graph", "node"]
        }

        labels = [0, 0, 1, -1, -1]

        results = evaluate_run(
            texts, topics_words, labels, split="val"
        )

        self.assertAlmostEqual(
            results["noise_share"], 0.4
        )

    def test_evaluate_run_test_split(self):
        texts = [
            "neural network learning",
            "neural network model",
            "graph node edges",
            "graph node model"
        ]

        topics_words = {
            0: ["neural", "network"],
            1: ["graph", "node"]
        }

        labels = [0, 0, 1, 1]

        results = evaluate_run(
            texts, topics_words, labels, split="test"
        )

        self.assertIn("test_npmi", results)
        self.assertIn("test_gensim_npmi", results)
        self.assertIn("test_diversity", results)

        self.assertNotIn("val_npmi", results)


if __name__ == "__main__":
    unittest.main()