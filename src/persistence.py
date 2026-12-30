"""Model persistence with joblib for Approach A, baselines, and Approach B (F4).

Saves a model bundle (topics_words, fitted predictor, params, metadata) to
`models/<method>.joblib` (git-ignored) and reloads it via a uniform interface:

    from src.persistence import save_model, load_model
    save_model("models/approach_a.joblib", method="approach_a",
               topics_words=topics_words, predictor=predictor, params=params)
    bundle = load_model("models/approach_a.joblib")
    labels = bundle.predict(texts)

For embedding-backed predictors (Approach A / Approach B), heavy in-memory
embedding matrices and local filesystem paths in `EmbeddingLookup` are stripped
before serialization and cleanly re-attached on `load_model()`.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from src.approach_a import (
    DEFAULT_SEED,
    NOISE_LABEL,
    EmbeddingLookup,
    make_approach_a_fit_fn,
)
from src.data import DEFAULT_INTERIM_PARQUET, DEFAULT_SPLIT_CSV, load_with_splits
from src.evaluation import evaluate_run
from src.features import DEFAULT_CACHE_DIR, DEFAULT_MODEL

DEFAULT_MODELS_DIR = Path("models")
DEFAULT_EXPERIMENTS_DIR = Path("reports/experiments")
FORMAT_VERSION = 1


@dataclass
class SavedModel:
    """Loaded topic model checkpoint with a uniform inference interface."""

    method: str
    topics_words: dict[int, list[str]]
    predictor: Any
    params: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    format_version: int = FORMAT_VERSION

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Predict topic IDs for `texts` using the loaded fitted predictor."""
        return np.asarray(self.predictor.predict(list(texts)))

    def features(self, texts: Sequence[str]) -> np.ndarray | None:
        """Return feature representation if the predictor exposes `.features()`."""
        features_fn = getattr(self.predictor, "features", None)
        if callable(features_fn):
            return features_fn(list(texts))
        return None

    def get_keywords(self, topic_id: int) -> list[str]:
        """Return the keyword list for a given topic ID (empty list for noise/unknown)."""
        return list(self.topics_words.get(int(topic_id), []))


def default_model_path(
    method: str,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Return the standard checkpoint path `models/<method>.joblib`."""
    return Path(models_dir) / f"{method}.joblib"


def _sanitize_value(value: Any) -> Any:
    """Convert Path objects to POSIX strings so checkpoints stay OS-independent."""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {k: _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_value(v) for v in value)
    return value


def _prepare_predictor_for_save(predictor: Any) -> tuple[Any, dict[str, Any] | None]:
    """Return a lightweight shallow copy of `predictor` plus EmbeddingLookup config."""
    lookup_config: dict[str, Any] | None = None
    pred_copy = copy.copy(predictor)

    lookup = getattr(pred_copy, "embedding_lookup", None)
    if lookup is not None:
        lookup_config = {
            "model_name": str(getattr(lookup, "model_name", DEFAULT_MODEL)),
            "batch_size": int(getattr(lookup, "batch_size", 128)),
        }
        pred_copy.embedding_lookup = None

    if hasattr(pred_copy, "_transform_cache") and isinstance(
        getattr(pred_copy, "_transform_cache"), dict
    ):
        pred_copy._transform_cache = {}

    if hasattr(pred_copy, "params") and isinstance(getattr(pred_copy, "params"), dict):
        pred_copy.params = _sanitize_value(pred_copy.params)

    return pred_copy, lookup_config


def save_model(
    path: str | Path,
    *,
    method: str,
    topics_words: dict[int | str, Sequence[str]],
    predictor: Any,
    params: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    compress: int = 3,
) -> Path:
    """Serialize a fitted topic model checkpoint to disk with joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clean_topics = {
        int(tid): list(words)
        for tid, words in topics_words.items()
        if int(tid) != NOISE_LABEL
    }
    clean_predictor, lookup_config = _prepare_predictor_for_save(predictor)

    merged_params = dict(getattr(predictor, "params", {}) or {})
    if params:
        merged_params.update(params)

    payload = {
        "format_version": FORMAT_VERSION,
        "method": str(method),
        "topics_words": clean_topics,
        "predictor": clean_predictor,
        "lookup_config": lookup_config,
        "params": _sanitize_value(merged_params),
        "metadata": _sanitize_value(dict(metadata or {})),
    }

    joblib.dump(payload, out_path, compress=compress)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[persistence] Saved '{method}' checkpoint -> {out_path} ({size_mb:.1f} MB)")
    return out_path


def load_model(
    path: str | Path,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    data_path: str | Path = DEFAULT_INTERIM_PARQUET,
    split_path: str | Path | None = DEFAULT_SPLIT_CSV,
    device: str | None = None,
) -> SavedModel:
    """Load a topic model checkpoint saved with `save_model()`."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{model_path}'. "
            "Download it from the shared Drive into models/ or build it with "
            "`python -m src.persistence build-approach-a`."
        )

    payload = joblib.load(model_path)
    if (
        not isinstance(payload, dict)
        or "predictor" not in payload
        or "topics_words" not in payload
    ):
        raise ValueError(f"Invalid checkpoint payload in '{model_path}'.")

    predictor = payload["predictor"]
    lookup_config = payload.get("lookup_config")
    if lookup_config is not None and hasattr(predictor, "embedding_lookup"):
        predictor.embedding_lookup = EmbeddingLookup(
            model_name=lookup_config["model_name"],
            cache_dir=cache_dir,
            data_path=data_path,
            split_path=split_path,
            device=device,
            batch_size=int(lookup_config.get("batch_size", 128)),
        )

    clean_topics = {
        int(tid): list(words)
        for tid, words in payload["topics_words"].items()
        if int(tid) != NOISE_LABEL
    }
    return SavedModel(
        method=str(payload.get("method", model_path.stem)),
        topics_words=clean_topics,
        predictor=predictor,
        params=dict(payload.get("params") or {}),
        metadata=dict(payload.get("metadata") or {}),
        format_version=int(payload.get("format_version", FORMAT_VERSION)),
    )


# ---------------------------------------------------------------------------
# Verification & Approach A Checkpoint Builder (CLI)
# ---------------------------------------------------------------------------


def _find_logged_final_val_npmi(
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
    method_prefix: str = "approach_a__",
) -> tuple[float | None, Path | None]:
    """Read `val_npmi` from the latest final_test run JSON for comparison."""
    exp_dir = Path(experiments_dir)
    if not exp_dir.exists():
        return None, None

    candidates = sorted(exp_dir.glob(f"{method_prefix}*.json"), reverse=True)
    for json_path in candidates:
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        params = data.get("params") or {}
        metrics = data.get("metrics") or {}
        if params.get("stage") == "final_test" or "test_npmi" in metrics:
            val_npmi = metrics.get("val_npmi")
            if val_npmi is not None:
                return float(val_npmi), json_path
    return None, None


def verify_checkpoint_on_val(
    model_path: str | Path,
    *,
    data_path: str | Path = DEFAULT_INTERIM_PARQUET,
    split_path: str | Path = DEFAULT_SPLIT_CSV,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    expected_val_npmi: float | None = None,
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
) -> dict[str, Any]:
    """Reload a checkpoint from disk and evaluate it on the validation split."""
    t0 = time.perf_counter()
    bundle = load_model(
        model_path,
        cache_dir=cache_dir,
        data_path=data_path,
        split_path=split_path,
    )
    df = load_with_splits(data_path, split_path).reset_index(drop=True)
    val_df = df[df["split"] == "val"]
    val_texts = val_df["clean_abstract"].tolist()
    val_categories = (
        val_df["primary_category"].to_numpy()
        if "primary_category" in val_df.columns
        else None
    )

    val_labels = bundle.predict(val_texts)
    val_X = bundle.features(val_texts)
    scores = evaluate_run(
        val_texts,
        bundle.topics_words,
        val_labels,
        split="val",
        X=val_X,
        categories=val_categories,
    )
    reloaded_npmi = scores.get("val_npmi", scores.get("npmi"))
    elapsed = round(time.perf_counter() - t0, 1)

    logged_path: Path | None = None
    if expected_val_npmi is None:
        expected_val_npmi, logged_path = _find_logged_final_val_npmi(
            experiments_dir=experiments_dir,
            method_prefix=f"{bundle.method}__",
        )

    print(
        f"[persistence] Reloaded '{bundle.method}' from {model_path} in {elapsed:.1f}s | "
        f"n_topics={len(bundle.topics_words)}, "
        + ", ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in scores.items()
            if v is not None
        )
    )

    if expected_val_npmi is not None and reloaded_npmi is not None:
        diff = abs(float(reloaded_npmi) - float(expected_val_npmi))
        matched_4dp = round(float(reloaded_npmi), 4) == round(float(expected_val_npmi), 4)
        src_note = f" ({logged_path.name})" if logged_path is not None else ""
        print(
            f"[persistence] val_npmi check{src_note}: "
            f"reloaded={float(reloaded_npmi):.6f} vs logged={float(expected_val_npmi):.6f} "
            f"(abs_diff={diff:.6f}, 4dp_match={matched_4dp})"
        )
        if not matched_4dp:
            raise AssertionError(
                f"Reloaded val_npmi ({reloaded_npmi:.6f}) does not match logged "
                f"val_npmi ({expected_val_npmi:.6f}) to 4 decimals!"
            )

    return {
        "method": bundle.method,
        "n_topics": len(bundle.topics_words),
        "scores": scores,
        "expected_val_npmi": expected_val_npmi,
        "elapsed_s": elapsed,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Save, load, and verify topic model checkpoints (F4)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build-approach-a",
        help="Fit Approach A on train only and save models/approach_a.joblib.",
    )
    p_build.add_argument("--data", type=Path, default=DEFAULT_INTERIM_PARQUET)
    p_build.add_argument("--split-ids", type=Path, default=DEFAULT_SPLIT_CSV)
    p_build.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_build.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p_build.add_argument("--mcs", type=int, default=1200)
    p_build.add_argument("--min-samples", type=int, default=120)
    p_build.add_argument("--n-neighbors", type=int, default=30)
    p_build.add_argument("--n-components", type=int, default=5)
    p_build.add_argument("--min-dist", type=float, default=0.0)
    p_build.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_build.add_argument("--compress", type=int, default=3)
    p_build.add_argument(
        "--output",
        type=Path,
        default=default_model_path("approach_a"),
    )
    p_build.add_argument(
        "--verify",
        action="store_true",
        help="Reload the saved file and verify val_npmi matches the logged final run to 4 decimals.",
    )
    p_build.add_argument("--expected-val-npmi", type=float, default=None)

    p_ver = sub.add_parser(
        "verify",
        help="Reload an existing .joblib checkpoint and verify val_npmi on the val split.",
    )
    p_ver.add_argument(
        "--model-path",
        type=Path,
        default=default_model_path("approach_a"),
    )
    p_ver.add_argument("--data", type=Path, default=DEFAULT_INTERIM_PARQUET)
    p_ver.add_argument("--split-ids", type=Path, default=DEFAULT_SPLIT_CSV)
    p_ver.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_ver.add_argument("--expected-val-npmi", type=float, default=None)

    return parser


def main() -> None:
    args = _build_cli().parse_args()

    if args.command == "build-approach-a":
        df = load_with_splits(args.data, args.split_ids).reset_index(drop=True)
        train_texts = df[df["split"] == "train"]["clean_abstract"].tolist()

        fit_fn = make_approach_a_fit_fn(
            min_cluster_size=args.mcs,
            min_samples=args.min_samples,
            umap_n_neighbors=args.n_neighbors,
            umap_n_components=args.n_components,
            umap_min_dist=args.min_dist,
            model_name=args.model,
            cache_dir=args.cache_dir,
            data_path=args.data,
            split_path=args.split_ids,
            seed=args.seed,
        )
        topics_words, _, predictor = fit_fn(train_texts, 0)

        save_model(
            args.output,
            method="approach_a",
            topics_words=topics_words,
            predictor=predictor,
            params=predictor.params,
            metadata={
                "split": "split_v1",
                "n_train": len(train_texts),
                "n_topics": len(topics_words),
            },
            compress=args.compress,
        )

        if args.verify:
            verify_checkpoint_on_val(
                args.output,
                data_path=args.data,
                split_path=args.split_ids,
                cache_dir=args.cache_dir,
                expected_val_npmi=args.expected_val_npmi,
            )

    elif args.command == "verify":
        verify_checkpoint_on_val(
            args.model_path,
            data_path=args.data,
            split_path=args.split_ids,
            cache_dir=args.cache_dir,
            expected_val_npmi=args.expected_val_npmi,
        )


if __name__ == "__main__":
    main()