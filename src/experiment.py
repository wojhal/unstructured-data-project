"""Shared experiment runner (T8, T9, T10).

One function, `run_experiment`, fits a topic method on the TRAIN split only,
labels validation and test papers with the fitted predictor, scores them and
logs exactly one run with `src.tracking.start_run`. Baseline, approach A and
approach B differ only in the `fit_fn` they pass in.

`fit_fn(train_texts, k)` must return `(topics_words, train_labels, predictor)`:
    - topics_words: dict {topic_id: [top words]}, noise (-1) not included
    - train_labels: one topic id per train text (-1 = noise, HDBSCAN only)
    - predictor:    object with predict(texts) -> one topic id per text.
                    Optional: predictor.features(texts) -> matrix X used for
                    the silhouette score (skipped when absent).

Example:
    from src.models import fit_lda
    from src.experiment import run_experiment
    result = run_experiment("baseline_lda", "baseline", fit_lda, k=20)

Exports written when export=True (see reports/TOPIC_EXPORT.md):
    reports/topics_<method>.csv          columns id, topic_id, split (all papers)
    reports/topic_keywords_<method>.json {"0": [10 words], ...}
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from src.data import load_with_splits

try:  # mlflow is only needed when a run is actually logged
    from src.tracking import project_root, start_run
except ImportError:  # pragma: no cover
    start_run = None

    def project_root() -> Path:
        return Path.cwd()

SEED = 42
NOISE_LABEL = -1
KEYWORDS_PER_TOPIC = 10
VALID_SPLITS = ("train", "val", "test")


# -- Scoring -------------------------------------------------------------------

def topic_diversity(topics_words: dict) -> float:
    """Share of unique words among all topic words (1.0 = no word repeated)."""
    all_words = [w for words in topics_words.values() for w in words]
    return len(set(all_words)) / len(all_words) if all_words else float("nan")


def fallback_evaluate(texts, topics_words, labels, X=None, categories=None) -> dict:
    """TEMPORARY scorer, used only while src.evaluation.evaluate_run does not exist.

    Delete this function (and the import fallback in `_resolve_evaluator`) once
    Michal S's evaluate_run is on develop.
    Returns unprefixed keys: npmi, diversity, silhouette, noise_share, nmi_category.
    """
    from src.evaluation import compute_npmi_coherence, silhouette_sampled

    labels = np.asarray(labels)
    npmi, _ = compute_npmi_coherence(list(texts), topics_words)
    silhouette = float("nan")
    if X is not None:
        silhouette = float(silhouette_sampled(X, labels, seed=SEED))
    nmi = float("nan")
    if categories is not None:
        nmi = float(normalized_mutual_info_score(np.asarray(categories), labels))
    return {
        "npmi": float(npmi),
        "diversity": topic_diversity(topics_words),
        "silhouette": silhouette,
        "noise_share": float(np.mean(labels == NOISE_LABEL)),
        "nmi_category": nmi,
    }


def _resolve_evaluator(evaluate_fn: Callable | None) -> tuple[Callable, str]:
    """Return (scorer, name). Order: explicit evaluate_fn, evaluate_run, fallback."""
    if evaluate_fn is not None:
        return evaluate_fn, "evaluate_fn (passed in)"
    try:
        from src.evaluation import evaluate_run  # written by Michal S (T4 v2)

        return evaluate_run, "src.evaluation.evaluate_run"
    except ImportError:
        return fallback_evaluate, "fallback_evaluate (TEMPORARY, evaluate_run not found)"


def _score_split(scorer, df_split, topics_words, labels, predictor) -> dict:
    """Score one split. Features X come from predictor.features when it exists."""
    texts = df_split["clean_abstract"].tolist()
    X = None
    features_fn = getattr(predictor, "features", None)
    if callable(features_fn):
        X = features_fn(texts)
    categories = (
        df_split["primary_category"].to_numpy()
        if "primary_category" in df_split.columns
        else None
    )
    return scorer(texts, topics_words, labels, X=X, categories=categories)


# -- Export --------------------------------------------------------------------

def _export_topics(df, labels_by_split, topics_words, method, reports_dir):
    """Write the topic assignments of ALL papers and the topic keywords."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    topic_ids = np.empty(len(df), dtype=int)
    for split, (index, labels) in labels_by_split.items():
        topic_ids[index] = labels
    table = pd.DataFrame(
        {"id": df["id"].astype(str).to_numpy(), "topic_id": topic_ids, "split": df["split"].to_numpy()}
    )
    csv_path = reports_dir / f"topics_{method}.csv"
    table.to_csv(csv_path, index=False)

    keywords = {
        str(tid): list(words)[:KEYWORDS_PER_TOPIC]
        for tid, words in topics_words.items()
        if int(tid) != NOISE_LABEL
    }
    json_path = reports_dir / f"topic_keywords_{method}.json"
    json_path.write_text(json.dumps(keywords, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return [csv_path, json_path]


# -- Runner --------------------------------------------------------------------

def run_experiment(
    method: str,
    approach: str,
    fit_fn: Callable,
    k: int,
    params: dict | None = None,
    evaluate_fn: Callable | None = None,
    export: bool = True,
    data_path: str | Path | None = None,
    split_path: str | Path | None = None,
    report_test: bool = False,
    reports_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit on train, label val/test, score, export and log one tracked run.

    Args:
        method: run family name, e.g. 'baseline_lda', 'baseline_kmeans',
            'approach_a', 'approach_b' (also used in the export file names).
        approach: 'baseline', 'A' or 'B' (tag used by compare.py).
        fit_fn: fit_fn(train_texts, k) -> (topics_words, train_labels, predictor).
        k: number of topics (passed to fit_fn; HDBSCAN-style methods may ignore it).
        params: extra parameters to record (vectorizer / encoder settings, ...).
        evaluate_fn: scorer, see module docstring; defaults to evaluate_run or
            the temporary fallback.
        export: write reports/topics_<method>.csv and topic_keywords_<method>.json.
        data_path, split_path: override the defaults of load_with_splits.
        report_test: also score the test split. Keep False while tuning and set
            True once, for the chosen configuration.
        reports_dir: output directory for exports (default: <project root>/reports).

    Returns:
        dict with 'metrics' and 'run_name'.
    """
    if start_run is None:
        raise ImportError("src.tracking could not be imported (is mlflow installed?).")
    t0 = time.perf_counter()

    # 1. Load data with the fixed split
    kwargs = {}
    if data_path is not None:
        kwargs["parquet_path"] = data_path
    if split_path is not None:
        kwargs["split_ids_path"] = split_path
    df = load_with_splits(**kwargs).reset_index(drop=True)
    bad = set(df["split"].unique()) - set(VALID_SPLITS)
    if bad:
        raise ValueError(f"Unexpected split labels: {sorted(bad)}")
    parts = {s: df[df["split"] == s] for s in VALID_SPLITS}
    if parts["train"].empty or parts["val"].empty:
        raise ValueError("Train and val splits must be non-empty.")

    # 2. Fit on TRAIN only
    train_texts = parts["train"]["clean_abstract"].tolist()
    topics_words, train_labels, predictor = fit_fn(train_texts, k)
    train_labels = np.asarray(train_labels)
    if len(train_labels) != len(train_texts):
        raise ValueError("fit_fn returned a different number of labels than train texts.")

    # 3. Label val and test with the fitted predictor (never refit)
    labels_by_split = {"train": (parts["train"].index.to_numpy(), train_labels)}
    for split in ("val", "test"):
        labels_by_split[split] = (
            parts[split].index.to_numpy(),
            np.asarray(predictor.predict(parts[split]["clean_abstract"].tolist())),
        )

    # 4. Score
    scorer, scorer_name = _resolve_evaluator(evaluate_fn)
    print(f"[experiment] Scorer: {scorer_name}")
    val = _score_split(scorer, parts["val"], topics_words, labels_by_split["val"][1], predictor)

    # 5. Metrics (names fixed by the team convention)
    n_topics = len([t for t in topics_words if int(t) != NOISE_LABEL])
    metrics: dict[str, Any] = {
        "val_npmi": val.get("npmi"),
        "val_diversity": val.get("diversity"),
        "val_silhouette": val.get("silhouette"),
        "n_topics": n_topics,
        "noise_share": val.get("noise_share"),
        "nmi_category": val.get("nmi_category"),
    }
    if report_test:
        test = _score_split(scorer, parts["test"], topics_words, labels_by_split["test"][1], predictor)
        metrics["test_npmi"] = test.get("npmi")
        metrics["test_diversity"] = test.get("diversity")

    # 6. Export, then log exactly one run
    reports_path = Path(reports_dir) if reports_dir is not None else project_root() / "reports"
    export_paths = _export_topics(df, labels_by_split, topics_words, method, reports_path) if export else []

    run_params = {"k": k, "fit_fn": getattr(fit_fn, "__name__", str(fit_fn)), "scorer": scorer_name}
    run_params.update(params or {})
    metrics["runtime_s"] = round(time.perf_counter() - t0, 1)

    with start_run(method=method, params=run_params, approach=approach) as run:
        run.log_metrics(metrics)
        for path in export_paths:
            run.log_artifact(path)
        run_name = run.run_name

    print(f"[experiment] {method}: " + ", ".join(
        f"{k_}={v:.4f}" if isinstance(v, float) else f"{k_}={v}" for k_, v in metrics.items()
    ))
    return {"metrics": metrics, "run_name": run_name}