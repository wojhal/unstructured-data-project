
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score


def compute_npmi_coherence(texts: list, topics_words: dict, epsilon: float = 1e-12) -> tuple:
    """
    Oblicza znormalizowaną punktową informację wzajemną (NPMI) dla zestawu słów kluczowych każdego tematu:
    NPMI(w_i, w_j) = [ log(P(w_i, w_j) / (P(w_i) * P(w_j))) ] / [ -log(P(w_i, w_j)) ]
    """
    # Zbudowanie słownika wszystkich unikalnych słów występujących w top słowach badanych modeli
    all_target_words = sorted(list({w for words in topics_words.values() for w in words}))
    vec = CountVectorizer(vocabulary=all_target_words, binary=True)
    doc_word_bin = vec.fit_transform(texts).astype(np.float64)
    n_docs = doc_word_bin.shape[0]

    # Prawdopodobieństwa marginalne P(w_i) oraz łączne P(w_i, w_j)
    word_probs = np.asarray(doc_word_bin.sum(axis=0)).flatten() / n_docs
    co_occ_matrix = (doc_word_bin.T @ doc_word_bin).toarray() / n_docs
    word_to_idx = {w: i for i, w in enumerate(all_target_words)}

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
                    pmi = np.log((p_ij + epsilon) / (p_i * p_j + epsilon))
                    npmi = pmi / (-np.log(p_ij + epsilon))
                else:
                    npmi = -1.0
                pair_scores.append(npmi)
        topic_npmi_scores[t_id] = float(np.mean(pair_scores)) if pair_scores else 0.0

    mean_npmi = float(np.mean(list(topic_npmi_scores.values())))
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
