"""Approach A: Sentence Embeddings + UMAP (5D) + HDBSCAN + c-TF-IDF (T9).

Compatible with `src.experiment.run_experiment`:
- Exposes `fit_approach_a(train_texts, k)` and `make_approach_a_fit_fn(...)`,
  returning `(topics_words, train_labels, predictor)`.
- Loads precomputed MiniLM embeddings from `data/interim/embeddings/` (with
  SentenceTransformer fallback for unseen texts) so `run_experiment` does not
  re-encode the corpus on CPU.
- Fits 5D UMAP and HDBSCAN strictly on TRAIN embeddings (`prediction_data=True`),
  and places held-out VAL/TEST documents via `umap.transform` +
  `hdbscan.approximate_predict` (never refitting on val/test).
- Computes BERTopic-style Class-based TF-IDF (c-TF-IDF) keywords strictly on
  TRAIN documents (top 10 letter-only unigrams per topic, noise `-1` excluded).
- Maps any dropped/unknown cluster IDs not present in `topics_words` to `-1`
  in `predict_with_probs`, keeping exports consistent with keyword JSONs.
- Exposes `predictor.features(texts)` (5D UMAP coordinates for silhouette) and
  `predictor.extra_metrics` (`train_dbcv` for DBCV relative validity and
  `train_noise_share`) for `src.experiment.run_experiment`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.metrics.pairwise import cosine_distances

from src.data import load_with_splits
from src.features import DEFAULT_CACHE_DIR, DEFAULT_MODEL, get_device, load_cached_embeddings

DEFAULT_INTERIM_PARQUET = Path("data/interim/arxiv_cs_lg_2018.parquet")
DEFAULT_SAMPLE_PARQUET = Path("data/sample/arxiv_cs_lg_sample_5k.parquet")
DEFAULT_SPLIT_CSV = Path("data/splits/split_ids.csv")

DEFAULT_SEED = 42
NOISE_LABEL = -1
KEYWORDS_PER_TOPIC = 10

# Extra stop words: "math" comes from the [MATH] placeholder inserted by src/data.py
CTFIDF_EXTRA_STOP_WORDS = frozenset({"math"})
CTFIDF_STOP_WORDS = sorted(ENGLISH_STOP_WORDS | CTFIDF_EXTRA_STOP_WORDS)


def _set_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def _text_key(text: str) -> bytes:
    """Compact 16-byte hash key for fast, low-memory text -> embedding lookup."""
    return hashlib.blake2b(str(text).encode("utf-8"), digest_size=16).digest()


def _batch_fingerprint(texts: Sequence[str]) -> bytes:
    """Deterministic fingerprint for an ordered list of texts."""
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(str(len(texts)).encode("utf-8"))
    for t in texts:
        hasher.update(b"\x00")
        hasher.update(str(t).encode("utf-8"))
    return hasher.digest()


# ---------------------------------------------------------------------------
# Precomputed Embedding Store (avoids re-encoding inside run_experiment)
# ---------------------------------------------------------------------------


class EmbeddingLookup:
    """Maps `clean_abstract` strings to precomputed L2-normalized float32 vectors.

    Builds a hash index from `load_with_splits(parquet, split_ids)` aligned with
    `embeddings_<model>.npy` and `embeddings_<model>_ids.npy`. Uncached texts are
    encoded on the fly with SentenceTransformer as a fallback.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        data_path: str | Path = DEFAULT_INTERIM_PARQUET,
        split_path: str | Path | None = DEFAULT_SPLIT_CSV,
        device: str | None = None,
        batch_size: int = 128,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.data_path = Path(data_path)
        self.split_path = Path(split_path) if split_path is not None else None
        self.device = device
        self.batch_size = batch_size

        self._embeddings: np.ndarray | None = None
        self._key_to_idx: dict[bytes, int] = {}
        self._st_model: Any | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        try:
            emb, emb_ids = load_cached_embeddings(
                model_name=self.model_name, cache_dir=self.cache_dir
            )
        except FileNotFoundError:
            print(
                f"[approach_a] No cached embeddings found in '{self.cache_dir}'. "
                "Will encode texts on the fly."
            )
            return

        if not self.data_path.exists():
            print(
                f"[approach_a] Parquet '{self.data_path}' not found for ID-to-text alignment. "
                "Will encode texts on the fly."
            )
            return

        if self.split_path is not None and self.split_path.exists():
            df = load_with_splits(self.data_path, self.split_path)
        else:
            df = pd.read_parquet(self.data_path)

        df_ids = df["id"].astype(str).to_numpy()
        if emb_ids is not None:
            emb_ids_str = np.asarray(emb_ids, dtype=str)
            if len(emb_ids_str) == len(df_ids) and np.array_equal(emb_ids_str, df_ids):
                aligned_emb = emb
            else:
                id_to_row = {doc_id: idx for idx, doc_id in enumerate(emb_ids_str)}
                keep_rows = []
                emb_rows = []
                for df_idx, doc_id in enumerate(df_ids):
                    row_idx = id_to_row.get(doc_id)
                    if row_idx is not None:
                        keep_rows.append(df_idx)
                        emb_rows.append(row_idx)
                df = df.iloc[keep_rows].reset_index(drop=True)
                aligned_emb = emb[emb_rows]
        else:
            if len(emb) != len(df):
                print(
                    f"[approach_a] Cached embeddings length ({len(emb):,}) != "
                    f"df length ({len(df):,}) and no `_ids.npy` sidecar found. "
                    "Will encode texts on the fly."
                )
                return
            aligned_emb = emb

        self._embeddings = np.asarray(aligned_emb, dtype=np.float32)
        texts = df["clean_abstract"].tolist()
        self._key_to_idx = {_text_key(t): idx for idx, t in enumerate(texts)}
        print(
            f"[approach_a] Indexed {len(self._key_to_idx):,} cached embeddings "
            f"{self._embeddings.shape} ({self.model_name})."
        )

    def _encode_missing(self, texts: list[str]) -> np.ndarray:
        from sentence_transformers import SentenceTransformer

        if self._st_model is None:
            resolved = get_device(self.device)
            print(
                f"[approach_a] Encoding {len(texts):,} uncached texts with "
                f"'{self.model_name}' on {resolved.upper()}..."
            )
            self._st_model = SentenceTransformer(self.model_name, device=resolved)

        vecs = self._st_model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) >= 500,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        vecs = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return np.divide(vecs, np.where(norms > 0, norms, 1.0)).astype(np.float32, copy=False)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings for `texts` using cache first."""
        self._ensure_loaded()
        text_list = [str(t) for t in texts]
        n = len(text_list)
        if n == 0:
            raise ValueError("Cannot embed an empty list of texts.")

        if self._embeddings is None or not self._key_to_idx:
            return self._encode_missing(text_list)

        indices = [self._key_to_idx.get(_text_key(t), -1) for t in text_list]
        missing_pos = [i for i, idx in enumerate(indices) if idx == -1]

        if not missing_pos:
            return self._embeddings[indices].astype(np.float32, copy=False)

        dim = self._embeddings.shape[1]
        out = np.empty((n, dim), dtype=np.float32)
        hit_pos = [i for i, idx in enumerate(indices) if idx != -1]
        if hit_pos:
            out[hit_pos] = self._embeddings[[indices[i] for i in hit_pos]]

        missing_texts = [text_list[i] for i in missing_pos]
        out[missing_pos] = self._encode_missing(missing_texts)
        return out


# Process-wide default store so repeated run_experiment calls reuse the same RAM index
_DEFAULT_LOOKUP: EmbeddingLookup | None = None


def get_default_lookup(
    model_name: str = DEFAULT_MODEL,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    data_path: str | Path = DEFAULT_INTERIM_PARQUET,
    split_path: str | Path | None = DEFAULT_SPLIT_CSV,
) -> EmbeddingLookup:
    """Return (or initialize) a reusable process-wide EmbeddingLookup."""
    global _DEFAULT_LOOKUP
    cache_dir_p = Path(cache_dir)
    data_path_p = Path(data_path)
    split_path_p = Path(split_path) if split_path is not None else None

    if (
        _DEFAULT_LOOKUP is None
        or _DEFAULT_LOOKUP.model_name != model_name
        or _DEFAULT_LOOKUP.cache_dir != cache_dir_p
        or _DEFAULT_LOOKUP.data_path != data_path_p
        or _DEFAULT_LOOKUP.split_path != split_path_p
    ):
        _DEFAULT_LOOKUP = EmbeddingLookup(
            model_name=model_name,
            cache_dir=cache_dir_p,
            data_path=data_path_p,
            split_path=split_path_p,
        )
    return _DEFAULT_LOOKUP


# ---------------------------------------------------------------------------
# Core Components: UMAP (5D / 2D), HDBSCAN, c-TF-IDF, Predictor
# ---------------------------------------------------------------------------


def fit_umap(
    embeddings_train: np.ndarray,
    n_neighbors: int = 30,
    n_components: int = 5,
    min_dist: float = 0.0,
    metric: str = "cosine",
    seed: int = DEFAULT_SEED,
):
    """Fit UMAP strictly on training embeddings."""
    import umap

    eff_neighbors = max(2, min(int(n_neighbors), len(embeddings_train) - 1))
    eff_components = max(1, min(int(n_components), len(embeddings_train) - 2))

    reducer = umap.UMAP(
        n_neighbors=eff_neighbors,
        n_components=eff_components,
        min_dist=float(min_dist),
        metric=metric,
        random_state=int(seed),
    )
    reducer.fit(embeddings_train)
    return reducer


def fit_hdbscan(
    embeddings_train_5d: np.ndarray,
    min_cluster_size: int = 100,
    min_samples: int | None = None,
    metric: str = "euclidean",
    cluster_selection_method: str = "eom",
):
    """Fit HDBSCAN strictly on 5D train embeddings with approximate_predict enabled."""
    import hdbscan

    eff_mcs = max(2, int(min_cluster_size))
    if min_samples is None:
        eff_min_samples = max(5, int(round(eff_mcs * 0.1)))
    else:
        eff_min_samples = max(1, int(min_samples))

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=eff_mcs,
        min_samples=eff_min_samples,
        metric=metric,
        cluster_selection_method=cluster_selection_method,
        gen_min_span_tree=True,
        prediction_data=True,
    )
    clusterer.fit(embeddings_train_5d)
    return clusterer


def extract_ctfidf_keywords(
    texts: Sequence[str],
    labels: np.ndarray | Sequence[int],
    top_n: int = KEYWORDS_PER_TOPIC,
    min_term_freq: int = 3,
    extra_stop_words: Sequence[str] | None = None,
) -> dict[int, list[str]]:
    """Extract top-N keywords per non-noise cluster using BERTopic-style c-TF-IDF.

    Formula (Grootendorst 2022):
        W_{c, t} = tf_{c, t} * log(1 + A / f_t)
    where:
        - tf_{c, t} is the L1-normalized term frequency of term t in cluster c,
        - f_t is the total frequency of term t across all non-noise clusters,
        - A is the average number of tokens per cluster.

    Uses lowercase letters-only unigram tokens (`[a-zA-Z]{2,}`), excluding
    noise cluster `-1` and the `"math"` placeholder. Note that this letters-only
    tokenization is stricter than the NPMI tokenizer in `src/evaluation.py`
    (which may retain alphanumeric tokens or different punctuation splits).
    """
    labels_arr = np.asarray(labels, dtype=int)
    frame = pd.DataFrame({"text": [str(t) for t in texts], "cluster": labels_arr})
    clustered = frame[frame["cluster"] != NOISE_LABEL]
    if clustered.empty:
        return {}

    docs_per_cluster = (
        clustered.groupby("cluster", sort=True)["text"].apply(" ".join).reset_index()
    )

    stop_words = list(CTFIDF_STOP_WORDS)
    if extra_stop_words:
        stop_words = sorted(set(stop_words) | {str(w).lower() for w in extra_stop_words})

    vectorizer = CountVectorizer(
        stop_words=stop_words,
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        ngram_range=(1, 1),
        min_df=1,
    )
    X_counts = vectorizer.fit_transform(docs_per_cluster["text"])
    vocab = vectorizer.get_feature_names_out()
    if len(vocab) == 0:
        return {}

    # Filter ultra-rare terms across all clusters (keeps NPMI clean on large corpora)
    term_totals = np.asarray(X_counts.sum(axis=0)).ravel().astype(np.float64)
    eff_min_freq = min_term_freq if (term_totals >= min_term_freq).sum() >= top_n else 1
    valid_vocab_mask = term_totals >= eff_min_freq
    if not valid_vocab_mask.all():
        X_counts = X_counts[:, valid_vocab_mask]
        vocab = vocab[valid_vocab_mask]
        term_totals = term_totals[valid_vocab_mask]

    # c-TF-IDF: tf_{c, t} * log(1 + A / f_t)
    cluster_lengths = np.asarray(X_counts.sum(axis=1)).ravel().astype(np.float64)
    avg_words_per_cluster = float(cluster_lengths.mean()) if len(cluster_lengths) > 0 else 1.0
    idf = np.log1p(avg_words_per_cluster / np.maximum(term_totals, 1.0))

    topics_words: dict[int, list[str]] = {}
    for row_idx, row in docs_per_cluster.iterrows():
        c_id = int(row["cluster"])
        row_counts = X_counts.getrow(row_idx).toarray().ravel().astype(np.float64)
        denom = cluster_lengths[row_idx] if cluster_lengths[row_idx] > 0 else 1.0
        scores = (row_counts / denom) * idf

        k = min(int(top_n), len(vocab))
        top_idx = np.argsort(scores)[-k:][::-1]
        words = [str(vocab[i]) for i in top_idx if scores[i] > 0]
        if words:
            topics_words[c_id] = words

    return topics_words


@dataclass
class ApproachAPredictor:
    """Predictor object conforming to `src.experiment.run_experiment`'s interface.

    Provides:
    - `predict(texts) -> np.ndarray` of topic IDs via `umap.transform` +
      `hdbscan.approximate_predict`, mapping any ID absent from `valid_ids` to `-1`.
    - `features(texts) -> np.ndarray` of 5D UMAP coordinates for silhouette scoring.
    - `extra_metrics: dict` with `train_dbcv` (DBCV relative validity) and
      `train_noise_share`, logged automatically by `src.experiment.run_experiment`.
    - `predict_with_probs(texts) -> (labels, probabilities, emb_5d)` for analysis.
    """

    umap_5d: Any
    clusterer: Any
    embedding_lookup: Any
    valid_ids: set[int] | None = None
    extra_metrics: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    _transform_cache: dict[bytes, np.ndarray] = field(default_factory=dict, repr=False)

    def _transform_5d(self, texts: Sequence[str]) -> np.ndarray:
        fp = _batch_fingerprint(texts)
        cached = self._transform_cache.get(fp)
        if cached is not None:
            return cached

        embeddings = self.embedding_lookup.encode(texts)
        emb_5d = np.asarray(self.umap_5d.transform(embeddings), dtype=np.float32)
        self._transform_cache[fp] = emb_5d
        return emb_5d

    def features(self, texts: Sequence[str]) -> np.ndarray:
        """Return 5D UMAP coordinates (used by `run_experiment` for silhouette score)."""
        return self._transform_5d(texts)

    def predict_with_probs(
        self, texts: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Place held-out texts with UMAP transform + HDBSCAN approximate_predict."""
        import hdbscan

        emb_5d = self._transform_5d(texts)
        labels, probs = hdbscan.approximate_predict(self.clusterer, emb_5d)
        labels_arr = np.asarray(labels, dtype=np.int32)
        probs_arr = np.asarray(probs, dtype=np.float32)

        if self.valid_ids is not None:
            if not self.valid_ids:
                labels_arr = np.full_like(labels_arr, NOISE_LABEL)
                probs_arr = np.zeros_like(probs_arr)
            else:
                keep_mask = np.isin(labels_arr, list(self.valid_ids))
                labels_arr = np.where(keep_mask, labels_arr, NOISE_LABEL).astype(
                    np.int32, copy=False
                )
                probs_arr = np.where(keep_mask, probs_arr, 0.0).astype(
                    np.float32, copy=False
                )

        return labels_arr, probs_arr, emb_5d

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Return topic IDs (`-1` for noise) for new documents without refitting."""
        labels, _, _ = self.predict_with_probs(texts)
        return labels


# ---------------------------------------------------------------------------
# In-Memory UMAP Cache for Multi-MCS Validation Sweeps
# ---------------------------------------------------------------------------


class UMAPSweepCache:
    """Reuses fitted 5D UMAP & split transforms across `min_cluster_size` sweeps.

    Strictly leak-free: UMAP is fitted on `train_texts` only and keyed by an
    exact fingerprint of `train_texts` + UMAP hyperparameters.
    """

    def __init__(self) -> None:
        self._reducers: dict[tuple[Any, ...], Any] = {}
        self._transforms: dict[tuple[Any, ...], dict[bytes, np.ndarray]] = {}

    def get_or_fit(
        self,
        train_texts: Sequence[str],
        embedding_lookup: EmbeddingLookup,
        n_neighbors: int,
        n_components: int,
        min_dist: float,
        metric: str,
        seed: int,
    ) -> tuple[Any, dict[bytes, np.ndarray]]:
        key = (
            _batch_fingerprint(train_texts),
            int(n_neighbors),
            int(n_components),
            float(min_dist),
            str(metric),
            int(seed),
        )
        if key not in self._reducers:
            t0 = time.perf_counter()
            train_emb = embedding_lookup.encode(train_texts)
            print(
                f"[approach_a] Fitting UMAP ({train_emb.shape[1]}D -> {n_components}D, "
                f"n_neighbors={n_neighbors}) on {len(train_texts):,} train docs..."
            )
            reducer = fit_umap(
                train_emb,
                n_neighbors=n_neighbors,
                n_components=n_components,
                min_dist=min_dist,
                metric=metric,
                seed=seed,
            )
            self._reducers[key] = reducer
            self._transforms[key] = {}
            print(f"[approach_a] Fitted UMAP 5D in {time.perf_counter() - t0:.1f}s.")
        else:
            print("[approach_a] Reusing cached 5D UMAP fitted on identical train split.")

        return self._reducers[key], self._transforms[key]


# ---------------------------------------------------------------------------
# Factory & Standard `fit_fn(train_texts, k)` for `src.experiment.run_experiment`
# ---------------------------------------------------------------------------


def _default_min_cluster_size(n_train: int) -> int:
    """Heuristic default when `fit_approach_a` is called without an explicit mcs."""
    if n_train >= 100_000:
        return 500
    if n_train >= 20_000:
        return 100
    return max(20, int(round(n_train * 0.015)))


def make_approach_a_fit_fn(
    min_cluster_size: int | None = None,
    min_samples: int | None = None,
    umap_n_neighbors: int = 30,
    umap_n_components: int = 5,
    umap_min_dist: float = 0.0,
    umap_metric: str = "cosine",
    cluster_selection_method: str = "eom",
    top_n_keywords: int = KEYWORDS_PER_TOPIC,
    model_name: str = DEFAULT_MODEL,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    data_path: str | Path = DEFAULT_INTERIM_PARQUET,
    split_path: str | Path | None = DEFAULT_SPLIT_CSV,
    seed: int = DEFAULT_SEED,
    umap_cache: UMAPSweepCache | None = None,
) -> Callable[[Sequence[str], int], tuple[dict[int, list[str]], np.ndarray, ApproachAPredictor]]:
    """Create a `fit_fn(train_texts, k)` compatible with `src.experiment.run_experiment`."""

    def fit_approach_a_configured(
        train_texts: Sequence[str],
        k: int = 0,
    ) -> tuple[dict[int, list[str]], np.ndarray, ApproachAPredictor]:
        _set_seed(seed)
        lookup = get_default_lookup(
            model_name=model_name,
            cache_dir=cache_dir,
            data_path=data_path,
            split_path=split_path,
        )

        # Resolve min_cluster_size: explicit factory arg > valid k >= 2 > heuristic
        if min_cluster_size is not None:
            eff_mcs = int(min_cluster_size)
        elif k is not None and int(k) >= 2:
            eff_mcs = int(k)
        else:
            eff_mcs = _default_min_cluster_size(len(train_texts))

        eff_min_samples = (
            int(min_samples) if min_samples is not None else max(5, int(round(eff_mcs * 0.1)))
        )

        if umap_cache is not None:
            umap_5d, shared_transform_cache = umap_cache.get_or_fit(
                train_texts=train_texts,
                embedding_lookup=lookup,
                n_neighbors=umap_n_neighbors,
                n_components=umap_n_components,
                min_dist=umap_min_dist,
                metric=umap_metric,
                seed=seed,
            )
        else:
            t0 = time.perf_counter()
            train_emb = lookup.encode(train_texts)
            print(
                f"[approach_a] Fitting UMAP ({train_emb.shape[1]}D -> {umap_n_components}D, "
                f"n_neighbors={umap_n_neighbors}) on {len(train_texts):,} train docs..."
            )
            umap_5d = fit_umap(
                train_emb,
                n_neighbors=umap_n_neighbors,
                n_components=umap_n_components,
                min_dist=umap_min_dist,
                metric=umap_metric,
                seed=seed,
            )
            shared_transform_cache = {}
            print(f"[approach_a] Fitted UMAP 5D in {time.perf_counter() - t0:.1f}s.")

        train_5d = np.asarray(umap_5d.embedding_, dtype=np.float32)

        t_hdb = time.perf_counter()
        clusterer = fit_hdbscan(
            train_5d,
            min_cluster_size=eff_mcs,
            min_samples=eff_min_samples,
            metric="euclidean",
            cluster_selection_method=cluster_selection_method,
        )
        train_labels = np.asarray(clusterer.labels_, dtype=np.int32)
        n_raw_topics = int(len([c for c in np.unique(train_labels) if c != NOISE_LABEL]))
        raw_dbcv = float(getattr(clusterer, "relative_validity_", float("nan")))
        dbcv_val = round(raw_dbcv, 4) if not np.isnan(raw_dbcv) else None

        topics_words = extract_ctfidf_keywords(
            train_texts,
            train_labels,
            top_n=top_n_keywords,
        )

        # Drop any cluster with zero surviving keywords to noise (-1) on train AND val/test
        valid_ids = set(topics_words.keys())
        if len(valid_ids) < n_raw_topics:
            if valid_ids:
                train_labels = np.where(
                    np.isin(train_labels, list(valid_ids)), train_labels, NOISE_LABEL
                ).astype(np.int32, copy=False)
            else:
                train_labels = np.full_like(train_labels, NOISE_LABEL)

        train_noise = round(float((train_labels == NOISE_LABEL).mean()), 4)
        extra_metrics: dict[str, Any] = {
            "train_dbcv": dbcv_val,
            "train_noise_share": train_noise,
        }
        print(
            f"[approach_a] HDBSCAN (mcs={eff_mcs}, min_samples={eff_min_samples}): "
            f"n_topics={len(valid_ids)}, train_noise={train_noise:.2%}, "
            f"DBCV (relative validity)={raw_dbcv:.4f} ({time.perf_counter() - t_hdb:.1f}s)"
        )

        predictor = ApproachAPredictor(
            umap_5d=umap_5d,
            clusterer=clusterer,
            embedding_lookup=lookup,
            valid_ids=valid_ids,
            extra_metrics=extra_metrics,
            params={
                "model_name": model_name,
                "umap_n_neighbors": int(umap_n_neighbors),
                "umap_n_components": int(umap_n_components),
                "umap_min_dist": float(umap_min_dist),
                "umap_metric": umap_metric,
                "min_cluster_size": int(eff_mcs),
                "min_samples": int(eff_min_samples),
                "cluster_selection_method": cluster_selection_method,
                "train_noise_share": train_noise,
                "train_dbcv": dbcv_val,
                "seed": int(seed),
            },
            _transform_cache=shared_transform_cache,
        )
        return topics_words, train_labels, predictor

    fit_approach_a_configured.__name__ = "fit_approach_a"
    return fit_approach_a_configured


def fit_approach_a(
    train_texts: Sequence[str],
    k: int = 0,
) -> tuple[dict[int, list[str]], np.ndarray, ApproachAPredictor]:
    """Direct `fit_fn(train_texts, k)` entry point for `src.experiment.run_experiment`.

    If `k >= 2`, `k` is used as HDBSCAN `min_cluster_size`; if `k <= 1`, a
    corpus-size heuristic is selected automatically.
    """
    fn = make_approach_a_fit_fn(min_cluster_size=k if (k is not None and int(k) >= 2) else None)
    return fn(train_texts, k)


# ---------------------------------------------------------------------------
# Analysis & Visualization Helpers (for notebooks/03_deep_models.ipynb)
# ---------------------------------------------------------------------------


def compute_umap_2d_coords(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    n_neighbors: int = 30,
    min_dist: float = 0.1,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Fit 2D UMAP strictly on train split and transform val/test for leak-free plotting."""
    train_mask = (df["split"] == "train").to_numpy()
    reducer_2d = fit_umap(
        embeddings[train_mask],
        n_neighbors=n_neighbors,
        n_components=2,
        min_dist=min_dist,
        metric="cosine",
        seed=seed,
    )
    coords = np.empty((len(df), 2), dtype=np.float32)
    coords[train_mask] = np.asarray(reducer_2d.embedding_, dtype=np.float32)
    if (~train_mask).any():
        coords[~train_mask] = np.asarray(
            reducer_2d.transform(embeddings[~train_mask]), dtype=np.float32
        )
    return coords


def get_representative_documents(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    labels: np.ndarray,
    text_col: str = "clean_abstract",
    top_n: int = 5,
) -> dict[int, list[dict[str, Any]]]:
    """Return top-N documents closest to each topic's normalized embedding centroid."""
    labels_arr = np.asarray(labels, dtype=int)
    valid_topics = sorted(int(c) for c in np.unique(labels_arr) if c != NOISE_LABEL)
    rep_docs: dict[int, list[dict[str, Any]]] = {}

    for c_id in valid_topics:
        idx = np.where(labels_arr == c_id)[0]
        vecs = embeddings[idx]
        centroid = vecs.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        dists = cosine_distances(vecs, centroid).ravel()
        top_local = dists.argsort()[:top_n]
        top_global = idx[top_local]

        rep_docs[c_id] = [
            {
                "id": str(df.iloc[g_idx]["id"]),
                "title": str(df.iloc[g_idx]["title"]),
                "abstract_snippet": str(df.iloc[g_idx][text_col])[:350],
                "cosine_distance": round(float(dists[pos]), 4),
            }
            for pos, g_idx in zip(top_local, top_global)
        ]
    return rep_docs


def analyze_noise_points(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    labels: np.ndarray,
    topics_words: dict[int, list[str]],
) -> pd.DataFrame:
    """Measure cosine distance of HDBSCAN noise (`-1`) papers to nearest topic centroid.

    Separates 'near-misses' (borderline documents close to a real topic) from
    'true outliers' (genuinely atypical or cross-disciplinary abstracts).
    """
    labels_arr = np.asarray(labels, dtype=int)
    valid_topics = sorted(int(c) for c in np.unique(labels_arr) if c != NOISE_LABEL)
    noise_idx = np.where(labels_arr == NOISE_LABEL)[0]

    if len(noise_idx) == 0 or not valid_topics:
        return pd.DataFrame(
            columns=["id", "title", "nearest_topic", "nearest_keywords", "cosine_dist_to_centroid"]
        )

    centroids = []
    for c_id in valid_topics:
        c_vec = embeddings[labels_arr == c_id].mean(axis=0, keepdims=True)
        norm = np.linalg.norm(c_vec)
        if norm > 0:
            c_vec = c_vec / norm
        centroids.append(c_vec[0])
    centroid_matrix = np.vstack(centroids)

    dists = cosine_distances(embeddings[noise_idx], centroid_matrix)
    min_dists = dists.min(axis=1)
    nearest_pos = dists.argmin(axis=1)
    nearest_ids = [valid_topics[p] for p in nearest_pos]

    result = pd.DataFrame(
        {
            "id": df.iloc[noise_idx]["id"].astype(str).to_numpy(),
            "title": df.iloc[noise_idx]["title"].astype(str).to_numpy(),
            "nearest_topic": nearest_ids,
            "nearest_keywords": [", ".join(topics_words.get(t, [])[:5]) for t in nearest_ids],
            "cosine_dist_to_centroid": np.round(min_dists.astype(float), 4),
        }
    )
    return result.sort_values("cosine_dist_to_centroid").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Experiment Runner Orchestration (via `src.experiment.run_experiment`)
# ---------------------------------------------------------------------------


def select_best_config(
    sweep_df: pd.DataFrame,
    min_target_topics: int = 10,
    max_target_topics: int = 45,
    max_noise_share: float = 0.4,
) -> pd.Series:
    """Select the best validation sweep row subject to topic-count and noise-share caps.

    Filters for `min_target_topics <= n_topics <= max_target_topics` AND
    `noise_share <= max_noise_share`, then ranks by highest `val_npmi`
    (tie-broken by lowest `noise_share`). Prints a clear warning if no
    configuration satisfies both constraints before falling back.
    """
    in_topic_range = (sweep_df["n_topics"] >= min_target_topics) & (
        sweep_df["n_topics"] <= max_target_topics
    )
    within_noise_cap = sweep_df["noise_share"].notna() & (
        sweep_df["noise_share"] <= max_noise_share
    )
    eligible = sweep_df[in_topic_range & within_noise_cap]

    if not eligible.empty:
        candidates = eligible
    else:
        obs_topics = (int(sweep_df["n_topics"].min()), int(sweep_df["n_topics"].max()))
        obs_noise = (
            round(float(sweep_df["noise_share"].min()), 4),
            round(float(sweep_df["noise_share"].max()), 4),
        )
        print(
            f"\n[approach_a][WARNING] No sweep configuration met BOTH constraints "
            f"(n_topics in [{min_target_topics}, {max_target_topics}] and "
            f"noise_share <= {max_noise_share:.2f}). "
            f"Observed ranges -> n_topics: {obs_topics}, noise_share: {obs_noise}. "
            "Falling back to all configs (preferring lowest noise_share, then highest val_npmi). "
            "Consider adjusting --mcs-grid."
        )
        return sweep_df.sort_values(
            by=["noise_share", "val_npmi"],
            ascending=[True, False],
            na_position="last",
        ).iloc[0]

    return candidates.sort_values(
        by=["val_npmi", "noise_share"],
        ascending=[False, True],
        na_position="last",
    ).iloc[0]


def run_approach_a_sweep_via_runner(
    mcs_grid: Sequence[int],
    data_path: str | Path = DEFAULT_INTERIM_PARQUET,
    split_path: str | Path = DEFAULT_SPLIT_CSV,
    umap_n_neighbors: int = 30,
    umap_n_components: int = 5,
    umap_min_dist: float = 0.0,
    model_name: str = DEFAULT_MODEL,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    seed: int = DEFAULT_SEED,
    run_final_test_export: bool = False,
    min_target_topics: int = 10,
    max_target_topics: int = 45,
    max_noise_share: float = 0.4,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Run a `min_cluster_size` validation sweep through `src.experiment.run_experiment`.

    Each grid point is logged as one run with `report_test=False, export=False`.
    If `run_final_test_export=True`, the best configuration on `val` (highest
    `val_npmi` within `[min_target_topics, max_target_topics]` and
    `noise_share <= max_noise_share`) is evaluated once with
    `report_test=True, export=True`, producing `reports/topics_approach_a.csv`
    and `reports/topic_keywords_approach_a.json`.
    """
    from src.experiment import run_experiment

    umap_cache = UMAPSweepCache()
    rows: list[dict[str, Any]] = []

    for mcs in mcs_grid:
        eff_min_samples = max(5, int(round(int(mcs) * 0.1)))
        fit_fn = make_approach_a_fit_fn(
            min_cluster_size=int(mcs),
            min_samples=eff_min_samples,
            umap_n_neighbors=umap_n_neighbors,
            umap_n_components=umap_n_components,
            umap_min_dist=umap_min_dist,
            model_name=model_name,
            cache_dir=cache_dir,
            data_path=DEFAULT_INTERIM_PARQUET if DEFAULT_INTERIM_PARQUET.exists() else data_path,
            split_path=split_path,
            seed=seed,
            umap_cache=umap_cache,
        )
        run_params = {
            "encoder": model_name,
            "umap_n_neighbors": int(umap_n_neighbors),
            "umap_n_components": int(umap_n_components),
            "umap_min_dist": float(umap_min_dist),
            "min_cluster_size": int(mcs),
            "min_samples": eff_min_samples,
            "seed": int(seed),
            "stage": "val_sweep",
        }
        res = run_experiment(
            method="approach_a",
            approach="A",
            fit_fn=fit_fn,
            k=0,
            params=run_params,
            export=False,
            data_path=data_path,
            split_path=split_path,
            report_test=False,
        )
        rows.append({"min_cluster_size": int(mcs), "run_name": res["run_name"], **res["metrics"]})

    sweep_df = pd.DataFrame(rows)
    final_res: dict[str, Any] | None = None

    if run_final_test_export and not sweep_df.empty:
        best_row = select_best_config(
            sweep_df=sweep_df,
            min_target_topics=min_target_topics,
            max_target_topics=max_target_topics,
            max_noise_share=max_noise_share,
        )
        best_mcs = int(best_row["min_cluster_size"])
        best_min_samples = max(5, int(round(best_mcs * 0.1)))

        print(
            f"\n[approach_a] Selected best min_cluster_size={best_mcs} "
            f"(n_topics={int(best_row['n_topics'])}, val_npmi={best_row.get('val_npmi')}, "
            f"noise_share={best_row.get('noise_share')}). Running final test + export..."
        )
        final_fit_fn = make_approach_a_fit_fn(
            min_cluster_size=best_mcs,
            min_samples=best_min_samples,
            umap_n_neighbors=umap_n_neighbors,
            umap_n_components=umap_n_components,
            umap_min_dist=umap_min_dist,
            model_name=model_name,
            cache_dir=cache_dir,
            data_path=DEFAULT_INTERIM_PARQUET if DEFAULT_INTERIM_PARQUET.exists() else data_path,
            split_path=split_path,
            seed=seed,
            umap_cache=umap_cache,
        )
        final_res = run_experiment(
            method="approach_a",
            approach="A",
            fit_fn=final_fit_fn,
            k=0,
            params={
                "encoder": model_name,
                "umap_n_neighbors": int(umap_n_neighbors),
                "umap_n_components": int(umap_n_components),
                "umap_min_dist": float(umap_min_dist),
                "min_cluster_size": best_mcs,
                "min_samples": best_min_samples,
                "seed": int(seed),
                "stage": "final_test",
            },
            export=True,
            data_path=data_path,
            split_path=split_path,
            report_test=True,
        )

    return sweep_df, final_res


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Approach A (MiniLM + UMAP 5D + HDBSCAN + c-TF-IDF) via src.experiment.run_experiment."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sample",
        action="store_true",
        help="Run a fast 5k sample smoke test via run_experiment (export=False, report_test=False).",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Run on the full cleaned corpus (data/interim/arxiv_cs_lg_2018.parquet).",
    )
    parser.add_argument("--data", type=Path, default=None, help="Override Parquet path.")
    parser.add_argument("--split-ids", type=Path, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--mcs-grid",
        type=int,
        nargs="+",
        default=None,
        help=(
            "List of HDBSCAN min_cluster_size values "
            "(default: [40] for --sample, [250, 500, 800, 1200, 1800] for --full)."
        ),
    )
    parser.add_argument("--n-neighbors", type=int, default=30)
    parser.add_argument("--n-components", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--max-noise-share",
        type=float,
        default=0.4,
        help="Maximum validation noise_share allowed when selecting the best config (default: 0.4).",
    )
    parser.add_argument(
        "--final-export",
        action="store_true",
        help="After the val sweep, run the best mcs with report_test=True and export=True.",
    )
    return parser


def main() -> None:
    args = _build_cli().parse_args()
    is_sample = args.sample or (not args.full and args.data is None)

    if args.data is not None:
        data_path = args.data
    elif is_sample:
        data_path = DEFAULT_SAMPLE_PARQUET
    else:
        data_path = DEFAULT_INTERIM_PARQUET

    if args.mcs_grid is not None:
        mcs_grid = args.mcs_grid
    elif is_sample:
        mcs_grid = [40]
    else:
        mcs_grid = [250, 500, 800, 1200, 1800]

    if is_sample and args.final_export:
        raise ValueError("Refusing to export final reports/topics_approach_a.csv from a 5k sample run.")

    sweep_df, final_res = run_approach_a_sweep_via_runner(
        mcs_grid=mcs_grid,
        data_path=data_path,
        split_path=args.split_ids,
        umap_n_neighbors=args.n_neighbors,
        umap_n_components=args.n_components,
        model_name=args.model,
        cache_dir=args.cache_dir,
        seed=args.seed,
        run_final_test_export=args.final_export,
        max_noise_share=args.max_noise_share,
    )

    print("\n=== Approach A Validation Sweep Summary ===")
    print(sweep_df.to_string(index=False))

    if final_res is not None:
        print("\n=== Final Test Run (Exported to reports/) ===")
        print(final_res)

    if is_sample:
        print(
            "\n[REMINDER] This was a 5k sample run. Per team rules ('No sample JSONs in commits'), "
            "remove the sample run JSON created by start_run before committing!"
        )


if __name__ == "__main__":
    main()
