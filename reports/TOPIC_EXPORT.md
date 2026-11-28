# Topic Export Contract

Shared output format for every final topic model so downstream evaluation (`T11`) and trend analysis (`T12`) can read all methods without per-model adapters.

## Files to export

Each final method writes two small files in `reports/` and commits both to git:

1. **`reports/topics_<method>.csv`**
2. **`reports/topic_keywords_<method>.json`**

Allowed `<method>` names:
- `baseline_lda`
- `baseline_kmeans`
- `approach_a`
- `approach_b`

Log both file paths as artifacts of the corresponding experiment run via `src/tracking.py` (`run.log_artifact("reports/topics_<method>.csv")` and `run.log_artifact("reports/topic_keywords_<method>.json")`).

## 1. Document topic assignments (`reports/topics_<method>.csv`)

Columns: `id,topic_id,split`

- **Full corpus coverage:** One row for every paper in the cleaned deduplicated corpus (`train`, `val`, and `test`, matching `data/splits/split_ids.csv`).
- **No leakage:** Fit the model on `train` only, then assign `val` and `test` documents using:
  - Baselines (`baseline_lda`, `baseline_kmeans`): `predictor.predict(texts)`
  - Approach A (`approach_a`): `umap.transform(X)` followed by `hdbscan.approximate_predict(clusterer, X_umap)`
  - Approach B (`approach_b`): `umap.transform(X)` followed by `kmeans.predict(X_umap)`
- **`id` (string):** arXiv identifier kept as a string. Always read and write with `dtype={"id": str}` (otherwise IDs such as `"1911.10"` silently turn into `"1911.1"` and fail to join).
- **`topic_id` (int):** Integer cluster/topic ID. `-1` denotes noise (HDBSCAN only).
- **`split` (string):** One of `train`, `val`, or `test`.

Example:

```csv
id,topic_id,split
1801.00512,4,train
1801.01587,-1,val
1911.10,12,test
```

## 2. Topic keywords (`reports/topic_keywords_<method>.json`)

JSON object mapping stringified integer topic IDs to their top 10 keywords, with **no entry for `-1`**:

```json
{
  "0": ["word1", "word2", "word3", "word4", "word5", "word6", "word7", "word8", "word9", "word10"],
  "1": ["graph", "node", "gnn", "edge", "message", "passing", "network", "layer", "representation", "benchmark"]
}
```

## Minimal export snippet

```python
import json
import pandas as pd

topics_df = pd.DataFrame({
    "id": df["id"].astype(str),
    "topic_id": topic_ids.astype(int),
    "split": df["split"].astype(str),
})
topics_df.to_csv("reports/topics_baseline_lda.csv", index=False)

clean_keywords = {str(int(k)): list(v[:10]) for k, v in topics_words.items() if int(k) != -1}
with open("reports/topic_keywords_baseline_lda.json", "w", encoding="utf-8") as f:
    json.dump(clean_keywords, f, indent=2)

# Inside `with start_run(...) as run:` (src/tracking.py)
run.log_artifact("reports/topics_baseline_lda.csv")
run.log_artifact("reports/topic_keywords_baseline_lda.json")
```

When reading back in pandas:

```python
topics_df = pd.read_csv("reports/topics_baseline_lda.csv", dtype={"id": str})
```

## Owners and schedule

| Export / consumer | Task | Owner | Target date |
| --- | --- | --- | --- |
| `baseline_lda`, `baseline_kmeans` | T8 | Michal R | Sunday 29 Nov |
| `approach_a` | T9 | Arek | Monday 30 Nov |
| `approach_b` | T10 | Michal R | Tuesday 1 Dec |
| Comparison & interpretability (reads all methods) | T11 | Michal S | Tuesday 1 Dec |
| Trend analysis (reads exported topics + keywords) | T12 | Oliwier | Tuesday 1 Dec |

## Producing trend outputs (T12)

Once a method's files are committed, generate the quarterly/yearly trend figures and summary tables with:

```bash
python -m src.viz --topics reports/topics_<method>.csv --keywords reports/topic_keywords_<method>.json
```
