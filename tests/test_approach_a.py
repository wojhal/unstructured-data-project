"""Unit tests for Approach A (T9: src/approach_a.py)."""

from __future__ import annotations

from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

from src.approach_a import (
    ApproachAPredictor,
    EmbeddingLookup,
    extract_ctfidf_keywords,
    select_best_config,
)


def test_extract_ctfidf_keywords_ignores_noise_and_caps_words() -> None:
    """c-TF-IDF must exclude noise (-1) and return at most 10 keywords per topic."""
    texts = [
        (
            "graph neural networks message passing topology laplacian spectral "
            "convolution node classification embedding subgraph attention [MATH]"
        ),
        (
            "graph convolution node representation message passing spectral "
            "laplacian propagation aggregation neighborhood subgraph [MATH]"
        ),
        (
            "federated learning privacy differential client backdoor attack "
            "decentralized poisoning security Byzantine defense aggregation [MATH]"
        ),
        (
            "federated optimization differential privacy client update attack "
            "defense poisoning decentralized communication robustness [MATH]"
        ),
        "outlier noise document unrelated astronomy nebula supernova",
        "another outlier noise document medieval pottery archaeology",
    ]
    labels = np.array([0, 0, 1, 1, -1, -1], dtype=np.int32)

    topics_words = extract_ctfidf_keywords(texts, labels, top_n=10, min_term_freq=1)

    assert -1 not in topics_words
    assert set(topics_words.keys()) == {0, 1}
    for words in topics_words.values():
        assert 1 <= len(words) <= 10
        assert "math" not in words
        assert "nebula" not in words
        assert "pottery" not in words


def test_predictor_contract_with_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Predictor returns 1 ID per text, maps unknown IDs to -1, and returns 5D features."""

    class StubLookup:
        def encode(self, texts):
            # Deterministic 8D vectors, one per text
            return np.arange(len(texts) * 8, dtype=np.float32).reshape(len(texts), 8)

    class StubUMAP:
        def __init__(self) -> None:
            self.transform_calls = 0

        def transform(self, X):
            self.transform_calls += 1
            return np.asarray(X[:, :5], dtype=np.float32)

    stub_hdbscan = types.ModuleType("hdbscan")
    # Cluster 2 is intentionally NOT in valid_ids -> must be mapped to -1
    stub_hdbscan.approximate_predict = lambda clusterer, X: (
        np.array([0, 2, -1, 1], dtype=np.int32),
        np.array([0.9, 0.8, 0.0, 0.7], dtype=np.float32),
    )
    monkeypatch.setitem(sys.modules, "hdbscan", stub_hdbscan)

    umap_stub = StubUMAP()
    predictor = ApproachAPredictor(
        umap_5d=umap_stub,
        clusterer=object(),
        embedding_lookup=StubLookup(),
        valid_ids={0, 1},
        extra_metrics={"train_dbcv": 0.4123, "train_noise_share": 0.18},
    )

    texts = ["doc a", "doc b", "doc c", "doc d"]
    labels = predictor.predict(texts)
    feats = predictor.features(texts)

    assert isinstance(labels, np.ndarray)
    assert labels.shape == (len(texts),)
    assert labels.tolist() == [0, -1, -1, 1]
    assert feats.shape == (len(texts), 5)
    assert feats.dtype == np.float32
    # Same batch should reuse cached 5D transform between predict() and features()
    assert umap_stub.transform_calls == 1
    assert predictor.extra_metrics == {"train_dbcv": 0.4123, "train_noise_share": 0.18}


def test_embedding_lookup_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EmbeddingLookup returns the exact cached vector on a cache hit without re-encoding."""
    cache_dir = tmp_path / "embeddings"
    cache_dir.mkdir()
    model_name = "tiny-test-model"

    # Intentionally store cached IDs in a different order than the parquet file
    cached_ids = np.array(["id_2", "id_0", "id_1"], dtype=str)
    cached_vecs = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],  # id_2
            [1.0, 0.0, 0.0, 0.0],  # id_0
            [0.0, 1.0, 0.0, 0.0],  # id_1
        ],
        dtype=np.float32,
    )
    np.save(cache_dir / f"embeddings_{model_name}.npy", cached_vecs)
    np.save(cache_dir / f"embeddings_{model_name}_ids.npy", cached_ids)

    df = pd.DataFrame(
        {
            "id": ["id_0", "id_1", "id_2"],
            "clean_abstract": ["alpha abstract", "beta abstract", "gamma abstract"],
        }
    )
    pq_path = tmp_path / "tiny_corpus.parquet"
    df.to_parquet(pq_path, index=False)

    lookup = EmbeddingLookup(
        model_name=model_name,
        cache_dir=cache_dir,
        data_path=pq_path,
        split_path=None,
    )

    def _fail_if_called(texts):
        raise AssertionError("Cache hit should never invoke _encode_missing!")

    monkeypatch.setattr(lookup, "_encode_missing", _fail_if_called)

    out = lookup.encode(["gamma abstract", "alpha abstract"])
    assert out.shape == (2, 4)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0], [0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(out[1], [1.0, 0.0, 0.0, 0.0])


def test_select_best_config_enforces_noise_cap_and_warns(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """select_best_config rejects high-noise configs and warns when none pass."""
    df_pass = pd.DataFrame(
        [
            {"min_cluster_size": 250, "n_topics": 25, "noise_share": 0.55, "val_npmi": 0.25},
            {"min_cluster_size": 500, "n_topics": 18, "noise_share": 0.30, "val_npmi": 0.14},
            {"min_cluster_size": 800, "n_topics": 12, "noise_share": 0.25, "val_npmi": 0.10},
        ]
    )
    best = select_best_config(df_pass, max_noise_share=0.4)
    assert int(best["min_cluster_size"]) == 500

    df_none = pd.DataFrame(
        [
            {"min_cluster_size": 250, "n_topics": 60, "noise_share": 0.55, "val_npmi": 0.25},
            {"min_cluster_size": 500, "n_topics": 50, "noise_share": 0.45, "val_npmi": 0.18},
        ]
    )
    fallback = select_best_config(df_none, max_noise_share=0.4)
    captured = capsys.readouterr()
    assert "WARNING" in captured.out
    assert int(fallback["min_cluster_size"]) == 500
