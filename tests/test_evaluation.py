
import unittest
import numpy as np

from src.evaluation import compute_npmi_coherence, silhouette_sampled


class TestEvaluation(unittest.TestCase):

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


if __name__ == "__main__":
    unittest.main()
