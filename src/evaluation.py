import numpy as np

import re
import warnings

from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    silhouette_score
)

from sklearn.feature_extraction.text import CountVectorizer
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel


def compute_npmi_coherence(
    texts: list,
    topics_words: dict,
    epsilon: float = 1e-12
) -> tuple:
    """
    Compute normalized pointwise mutual information (NPMI)
    for the keywords of each topic.
    """

    all_target_words = sorted(
        list({w for words in topics_words.values() for w in words})
    )

    vec = CountVectorizer(
        vocabulary=all_target_words,
        binary=True
    )

    doc_word_bin = vec.fit_transform(texts).astype(np.float64)
    n_docs = doc_word_bin.shape[0]

    word_probs = np.asarray(
        doc_word_bin.sum(axis=0)
    ).flatten() / n_docs

    co_occ_matrix = (
        doc_word_bin.T @ doc_word_bin
    ).toarray() / n_docs

    word_to_idx = {
        w: i for i, w in enumerate(all_target_words)
    }

    topic_npmi_scores = {}

    for t_id, words in topics_words.items():
        pair_scores = []

        for i in range(len(words)):
            for j in range(i + 1, len(words)):

                idx_i = word_to_idx.get(words[i])
                idx_j = word_to_idx.get(words[j])

                p_i = word_probs[idx_i]
                p_j = word_probs[idx_j]
                p_ij = co_occ_matrix[idx_i, idx_j]

                if p_ij > 0 and p_i > 0 and p_j > 0:
                    pmi = np.log(
                        (p_ij + epsilon) /
                        (p_i * p_j + epsilon)
                    )

                    npmi = pmi / (-np.log(p_ij + epsilon))

                else:
                    npmi = -1.0

                pair_scores.append(npmi)

        topic_npmi_scores[t_id] = (
            float(np.mean(pair_scores))
            if pair_scores else 0.0
        )

    mean_npmi = float(
        np.mean(list(topic_npmi_scores.values()))
    )

    return mean_npmi, topic_npmi_scores


def silhouette_sampled(X, labels, sample_size=10000, seed=42):
    """Calculate silhouette score after excluding noise points."""

    labels = np.asarray(labels)

    mask = labels != -1

    X_filtered = X[mask]
    labels_filtered = labels[mask]

    n_clusters = len(np.unique(labels_filtered))

    if n_clusters < 2 or n_clusters >= len(labels_filtered):
        return np.nan

    return silhouette_score(
        X_filtered,
        labels_filtered,
        sample_size=sample_size,
        random_state=seed
    )


def compute_gensim_npmi(texts, topics_words):
    """Calculate topic coherence using Gensim c_npmi."""
    # analyze the text taking punctuation into account
    tokenized_texts = [
        re.findall(r"(?u)\b\w\w+\b", text.lower()) for text in texts
    ]

    dictionary = Dictionary(tokenized_texts)

    topic_ids = list(topics_words.keys())
    topics = list(topics_words.values())
    # try/except in case of the bare token not in validation texts
    try:
        coherence_model = CoherenceModel(
            topics=topics,
            texts=tokenized_texts,
            dictionary=dictionary,
            coherence="c_npmi",
            processes=1
        )

        scores = coherence_model.get_coherence_per_topic()
    except (ValueError, KeyError) as exc:
        warnings.warn(f"Gensim c_npmi skipped: {exc}")
        return float("nan"), {topic_id: float("nan") for topic_id in topic_ids}
        
    topic_scores = {
        topic_id: float(score)
        for topic_id, score in zip(topic_ids, scores)
    }

    mean_score = float(np.mean(scores))

    return mean_score, topic_scores


def compute_topic_diversity(topics_words):
    """Calculate the proportion of unique topic words."""

    all_words = [
        word
        for words in topics_words.values()
        for word in words
    ]

    if len(all_words) == 0:
        return np.nan

    unique_words = set(all_words)

    return len(unique_words) / len(all_words)


def compute_noise_percentage(labels):
    """Calculate the percentage of noise points."""

    labels = np.asarray(labels)

    if len(labels) == 0:
        return np.nan

    noise_count = np.sum(labels == -1)

    return float(noise_count / len(labels) * 100)


def compute_nmi(true_labels, predicted_labels):
    """Calculate Normalized Mutual Information."""

    return float(
        normalized_mutual_info_score(
            true_labels, predicted_labels
        )
    )


def compute_ari(true_labels, predicted_labels):
    """Calculate Adjusted Rand Index."""

    return float(
        adjusted_rand_score(
            true_labels, predicted_labels
        )
    )


def evaluate_run(
    texts,
    topics_words,
    labels,
    split,
    X=None,
    categories=None
):
    """
    Evaluate a clustering run using common evaluation metrics.

    Metric names are compatible with the comparison module.
    Noise share is returned as a fraction between 0 and 1.
    Silhouette, NMI and ARI are optional metrics.
    """

    npmi, _ = compute_npmi_coherence(
        texts, topics_words
    )

    gensim_npmi, _ = compute_gensim_npmi(
        texts, topics_words
    )

    results = {
        "n_topics": len(topics_words),
        "noise_share": compute_noise_percentage(labels) / 100,
        f"{split}_npmi": npmi,
        f"{split}_gensim_npmi": gensim_npmi,
        f"{split}_diversity": compute_topic_diversity(topics_words)
    }

    if X is not None:
        results[f"{split}_silhouette"] = silhouette_sampled(
            X, labels
        )

    if categories is not None:
        results["nmi_category"] = compute_nmi(
            categories, labels
        )

        results["ari_category"] = compute_ari(
            categories, labels
        )

    return results
