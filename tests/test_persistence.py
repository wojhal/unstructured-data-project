"""Unit tests for model persistence (F4: src/persistence.py)."""

from __future__ import annotations

from pathlib import Path
import sys
import types

import joblib
import numpy as np
import pytest

from src.approach_a import ApproachAPredictor, EmbeddingLookup
from src.models import fit_kmeans_tfidf, fit_lda
from src.persistence import load_model, save_model


class _StubUMAP5D:
    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X[:, :5], dtype=np.float32)


def test_save_and_load_approach_a_strips_lookup_and_reattaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Approach A checkpoint must not serialize cached embeddings and must predict after reload."""
    stub_hdbscan = types.ModuleType("hdbscan")
    stub_hdbscan.approximate_predict = lambda clusterer, X: (
        np.array([0, 1, -1][: len(X)], dtype=np.int32),
        np.array([0.9, 0.8, 0.0][: len(X)], dtype=np.float32),
    )
    monkeypatch.setitem(sys.modules, "hdbscan", stub_hdbscan)

    lookup = EmbeddingLookup(
        model_name="tiny-dummy-model",
        cache_dir=tmp_path / "emb",
        data_path=tmp_path / "missing.parquet",
        split_path=None,
    )
    # Simulate a loaded in-memory cache that must NOT be dumped into the joblib file
    lookup._embeddings = np.ones((5, 8), dtype=np.float32)
    lookup._key_to_idx = {b"dummy": 0}
    lookup._loaded = True

    predictor = ApproachAPredictor(
        umap_5d=_StubUMAP5D(),
        clusterer={"dummy": True},
        embedding_lookup=lookup,
        valid_ids={0, 1},
        params={"model_name": "tiny-dummy-model", "seed": 42},
        _transform_cache={b"cached": np.zeros((2, 5), dtype=np.float32)},
    )
    topics_words = {0: ["graph", "node"], 1: ["policy", "agent"], -1: ["ignore"]}

    out_path = tmp_path / "models" / "approach_a.joblib"
    save_model(
        out_path,
        method="approach_a",
        topics_words=topics_words,
        predictor=predictor,
        params={"extra_path": tmp_path / "some_dir"},
        metadata={"source_file": tmp_path / "meta.csv"},
    )

    # Original in-memory predictor must not be mutated
    assert predictor.embedding_lookup is lookup
    assert predictor._transform_cache

    # Raw payload on disk must have no heavy lookup or Path objects
    raw = joblib.load(out_path)
    assert raw["predictor"].embedding_lookup is None
    assert raw["predictor"]._transform_cache == {}
    assert raw["lookup_config"]["model_name"] == "tiny-dummy-model"
    assert isinstance(raw["params"]["extra_path"], str)
    assert isinstance(raw["metadata"]["source_file"], str)
    assert -1 not in raw["topics_words"]

    # Reload and verify inference with a mocked encoder on the re-attached lookup
    loaded = load_model(
        out_path,
        cache_dir=tmp_path / "emb",
        data_path=tmp_path / "missing.parquet",
        split_path=None,
    )
    assert loaded.method == "approach_a"
    assert loaded.topics_words == {0: ["graph", "node"], 1: ["policy", "agent"]}
    assert isinstance(loaded.predictor.embedding_lookup, EmbeddingLookup)
    assert loaded.predictor.embedding_lookup.model_name == "tiny-dummy-model"
    assert loaded.get_keywords(0) == ["graph", "node"]
    assert loaded.get_keywords(-1) == []

    monkeypatch.setattr(
        loaded.predictor.embedding_lookup,
        "encode",
        lambda texts: np.arange(len(texts) * 8, dtype=np.float32).reshape(len(texts), 8),
    )
    labels = loaded.predict(["doc 1", "doc 2", "doc 3"])
    feats = loaded.features(["doc 1", "doc 2", "doc 3"])
    assert labels.tolist() == [0, 1, -1]
    assert feats is not None and feats.shape == (3, 5)


@pytest.mark.parametrize("method,fit_fn", [("baseline_lda", fit_lda), ("baseline_kmeans", fit_kmeans_tfidf)])
def test_save_and_load_baselines_reproduce_predictions(
    tmp_path: Path, method: str, fit_fn
) -> None:
    """The same save_model/load_model interface works identically for LDA and k-means baselines."""
    texts = (
        ["graph neural network node message passing spectral embedding"] * 7
        + ["reinforcement policy agent reward trajectory control bandit"] * 7
    )
    topics_words, _, predictor = fit_fn(texts, k=2, top_n=5)
    expected_labels = predictor.predict(texts)

    out_path = tmp_path / f"{method}.joblib"
    save_model(out_path, method=method, topics_words=topics_words, predictor=predictor, params={"k": 2})

    loaded = load_model(out_path)
    assert loaded.method == method
    assert loaded.topics_words == topics_words
    np.testing.assert_array_equal(loaded.predict(texts), expected_labels)
    assert loaded.features(texts).shape[0] == len(texts)


def test_load_model_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "does_not_exist.joblib")