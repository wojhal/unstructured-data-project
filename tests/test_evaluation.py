import unittest
import numpy as np

from src.evaluation import (
    compute_npmi_coherence,
    silhouette_sampled,
    compute_gensim_npmi,
    compute_topic_diversity,
    compute_noise_percentage,
    compute_nmi,
    compute_ari
)


class TestEvaluation(unittest.TestCase):

    # T4 v1 - existing tests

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

    # T4 v2 - new tests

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


if __name__ == "__main__":
    unittest.main()