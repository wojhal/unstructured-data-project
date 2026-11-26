# MLflow tracking

## Files: `src/tracking.py` (logging and import), `src/compare.py` (comparison table).

## Idea in one picture

```
 your run (notebook / script)
        |  with start_run(...) as run: run.log_metrics(...)
        v
 +-------------------------+        +-----------------------------------+
 | local MLflow database   |        | reports/experiments/<run>.json    |
 | mlruns/mlruns.db        |        | one small file per run            |
 | NOT committed           |        | COMMITTED (the shared record)     |
 +-------------------------+        +-----------------------------------+
        ^                                       |  git add / commit / push / pull
        |  python -m src.tracking sync          v
        +------------------------------ everybody's JSON files
                                                |  python -m src.compare
                                                v
                                   reports/comparison_table.csv / .tex
```

- Writing a run does both things automatically: MLflow entry in your own database and one JSON file.
- The binary database cannot be merged by git, so it stays local. The JSON files can be merged (one file per run, so two people never edit the same file).
- After `git pull`, `python -m src.tracking sync` imports teammates' runs into your local MLflow, so the UI shows the whole team.

## Rules (Important)

1. Log every experiment with `start_run(...)`.

2. Commit `reports/experiments/*.json` together with the code that produced the run (same pull request). Never edit a JSON file by hand.

3. Never commit `mlruns/` contents (database, artifacts). It is local only.

4. Failed runs are written with `status: FAILED` and are ignored by the comparison table. Do not delete other people's files.

5. The comparison table lists all finished runs. The run marked `best` (highest validation score per method) is the one reported in the report; never choose a run by its test score.

6. From Colab / Kaggle: the JSON is written in the notebook's `reports/experiments/`. Download it, put it in your local clone, commit it. (Or mount the Drive and clone the repo there.)

7. Use the shared naming below, so the table lines up.

## Naming

Run identity (arguments of `start_run`):
- `method`: short family name, e.g. `lda_tfidf`, `kmeans_tfidf`, `umap_hdbscan_minilm`, `umap_kmeans_mpnet`
- `approach`: `baseline`, `A` or `B`
- `split`: `split_v1` (change only if the split changes)

Metric names (always `<split>_<metric>`, or a plain name if it has no split):
`val_npmi`, `test_npmi`, `val_diversity`, `test_diversity`, `val_silhouette`, `n_topics`, `noise_share`, `nmi_category`, `runtime_s`

Parameter names: use the library names, e.g. `k`, `max_features`, `encoder`, `umap_n_neighbors`, `umap_n_components`, `min_cluster_size`.

`seed`, `split`, git hash and user are added automatically.

## Commands

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlruns.db    # browse runs, then open http://localhost:5000
python -m src.tracking sync                                  # import teammates' runs after git pull
python -m src.compare                                        # all runs -> reports/comparison_table.csv; best per method -> .tex
```

## Final statements

- Michal S keeps the evaluation module and the analysis part (error analysis, interpretability, figures) and reads the table from `src/compare.py`.

- Metric names in section 3 are binding, since Michal S's evaluation module must return exactly these names.

- The default selected metric run for the table for picking `best` is `val_npmi`, stored as `SELECT_METRIC` in `src/compare.py`.