# Topic 2: *Topic discovery & trend analysis of scientific abstracts*

## Idea

Cluster a corpus of research abstracts into topics and track how topics rise and fall over
time.

## Data

  - **Dataset Name:** arXiv Dataset
  - **Source/URL:** https://www.kaggle.com/datasets/Cornell-University/arxiv?resource=download
  - **License:** CC0: Public Domain
  - **Compliance Note:** Data is in the public domain and permits unrestricted use, modification, and redistribution for our project pipeline without requiring permission.

## Methods

Sentence embeddings+clustering(k-means/HDBSCAN)+UMAPvisualisation; compare with classical LDA; temporal trend plots.

## Stretch 

Topic labelling with an LLM; coherence-metric evaluation.

## Compute Access
 
  - **Primary Compute:** Local CPU [e.g. Apple M1] 
  - **Fallback Compute:** Google Colab Free Tier if local processing becomes too slow
  
## Team and roles

| Person | Main role | Owns |
| --- | --- | --- |
| Wojtek | Team Lead, experiment tracking | Repo and branches, task board, tracking wrapper, final integration and slides |
| Arek | Data Engineer, approach A | Data download and cleaning, train/val/test split, embeddings, UMAP + HDBSCAN |
| Michal R | Modeler | Classical baselines (TF-IDF + LDA / k-means), approach B (second encoder) |
| Michal S | Analyst | Evaluation metrics, model comparison, error analysis, interpretability |
| Oliwier Arent | Analyst / Communicator | EDA notebook, topic trend plots, slide design |

Everyone helps wherever needed; the roles say who is responsible for what.

## How to obtain the data:

The raw file is about 5.7 GB and is **not stored in git** (`data/raw/` is in `.gitignore`). Every team member downloads it once if reproducing from scratch:

1. **Option A, Kaggle CLI.** Create an API token in your Kaggle account settings and save it as `~/.kaggle/kaggle.json` (never commit it). Then, from the repository root:
   ```bash
   kaggle datasets download -d Cornell-University/arxiv -p data/raw --unzip
   ```
2. **Option B, manual.** Open the Kaggle link above, click *Download*, unzip the archive and move the file into `data/raw/`.
3. Check that this file exists: `data/raw/arxiv-metadata-oai-snapshot.json` (one JSON record per line).
4. **Build the cleaned parquet and 5k sample** (streams the JSON, filters `cs.LG` with `versions[0]['created'] >= 2018`, cleans LaTeX abstracts):
   ```bash
   python -m src.data prepare
   ```

Smaller files you may use instead of the full download:
- `data/sample/arxiv_cs_lg_sample_5k.parquet`: 5,000 real `cs.LG` abstracts (stratified by year, seed 42), committed to git for quick development.
- `data/interim/arxiv_cs_lg_2018.parquet`: full cleaned `cs.LG` corpus produced by `src/data.py`, shared on the team Drive - link: [Google Drive](https://drive.google.com/drive/folders/1Z3EfU3_aAXfZD6eG_qbFNimITYSYT0iR?usp=share_link). 
Download `arxiv_cs_lg_2018.parquet` from the folder and put it in `data/interim/`.

The team Drive holds the large files that do not fit in git: the full cleaned corpus `arxiv_cs_lg_2018.parquet` and, later, the cached embeddings. Everything in it is a derived file that can be rebuilt from the raw data. The raw 5.7 GB arXiv file is not on the Drive.

Subset used in the project: category `cs.LG`, papers first submitted in 2018 or later (date taken from `versions[0]['created']`, not `update_date`). Planned train/val/test split: 80/10/10, stratified by year, seed 42, IDs saved in `data/splits/split_ids.csv`.

Split sizes (after removing duplicates): train 220924 / val 27615 / test 27616 (total 276155).

| Split | Papers | Share |
| --- | ---: | ---: |
| `train` | 220924 | 80% |
| `val` | 27615 | 10% |
| `test` | 27616 | 10% |
| **Total** | **276155** | **100%** |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## *Generating embeddings (Colab / Kaggle GPU):*

Dense embeddings are computed via `src/features.py` (`embed_corpus(texts, model_name='all-MiniLM-L6-v2', device=None)`), which auto-detects **CUDA**, **Apple MPS**, or **CPU**, outputs `float32` L2-normalized vectors, and caches both `embeddings_<model>.npy` and aligned `embeddings_<model>_ids.npy` in the exact row order of `load_with_splits()`.

Computing the embeddings takes hours on a laptop CPU and minutes on a GPU, so one person runs it on Colab and everyone else downloads the result from the shared Drive folder.

To compute embeddings on Google Colab (T4 GPU):

1. Open a Colab notebook and select **Runtime → Change runtime type → T4 GPU**.
2. Mount Google Drive, clone the repository, and install dependencies:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")

   !git clone -b develop https://github.com/wojhal/unstructured-data-project.git unstructured-data-project
   %cd unstructured-data-project
   !pip install -q sentence-transformers pyarrow
   ```
3. Run the CLI pointing `--cache-dir` to the shared Drive folder:
   ```bash
   !python -m src.features \
     --data "/content/drive/MyDrive/unstructured-data-project/arxiv_cs_lg_2018.parquet" \
     --split-ids data/splits/split_ids.csv \
     --model all-MiniLM-L6-v2 \
     --cache-dir "/content/drive/MyDrive/unstructured-data-project/embeddings" \
     --batch-size 256 \
     --chunk-size 25000
   ```
   If the session is interrupted, run the same command again. It resumes from the saved chunks.
4. For Approach B, reuse the same command with `--model all-mpnet-base-v2` or `--model allenai-specter`.
5. Locally, download `embeddings_all-MiniLM-L6-v2.npy` and `embeddings_all-MiniLM-L6-v2_ids.npy` from the Drive folder and place them in `data/interim/embeddings/`. These files are not committed to git. Load them with `load_cached_embeddings()` from `src/features.py`.

## Project documentation

- [`CONTRIBUTING.md`](CONTRIBUTING.md): how we work together. Branches and their naming, how to open a pull request and who reviews it, rules for notebooks and seeds, which files must never be committed, and the deadlines (gates).
- [`MLFLOW_TRACKING.md`](MLFLOW_TRACKING.md): how we log experiments. How runs are recorded with `src/tracking.py`, which run logs are committed, the shared names of metrics and parameters, how to open the MLflow UI and how to build the comparison table with `src/compare.py`.

## Git workflow

`main` changes only by a pull request from `develop` at the end of the project. Work on your own branches and open pull requests into `develop` with one review. Logic lives in `src/`; notebooks only call it. Never commit `data/raw/`, `data/interim/` or `models/`. Details are in [`CONTRIBUTING.md`](CONTRIBUTING.md).
