# Topic 2: *Topic discovery & trend analysis of scientific abstracts*

## Idea

Cluster a corpus of research abstracts into topics and track how topics rise and fall over
time.

## Data

  - **Dataset Name:** arXiv Dataset
  - **Source/URL:** https://www.kaggle.com/datasets/Cornell-University/arxiv?resource=download
  - **License:** CC0: Public Domain
  - **Compliance Note:** Data is in the public domain and permits unrestricted use, modification, and redistribution for our project pipeline without requiring permission.

## Data used 

The raw file is about 5.7 GB and holds $2+$ mln papers therefore, after initial EDA we decided to use the subset of category `cs.LG`, papers first submitted in 2018 or later.

Data were splitted, stratified by year, with seed 42, IDs of the articles saved in `data/splits/split_ids.csv`.

Split sizes:

| Split | Papers | Share |
| --- | ---: | ---: |
| `train` | 220924 | 80% |
| `val` | 27615 | 10% |
| `test` | 27616 | 10% |
| **Total** | **276155** | **100%** |

### Models

| Method | Representation | Clustering | Topic words |
| --- | --- | --- | --- |
| Baseline: LDA | Word counts (`CountVectorizer`) | Latent Dirichlet Allocation | Top words per topic |
| Baseline: k-means | TF-IDF | k-means | Top TF-IDF words of each centroid |
| Approach A | `all-MiniLM-L6-v2` sentence embeddings | 5D UMAP (cosine) + HDBSCAN | c-TF-IDF, 10 words per topic |
| Approach B | `all-mpnet-base-v2` sentence embeddings | UMAP + k-means | c-TF-IDF, 10 words per topic |

## Stretch 

   - **Coherence-metric evaluation:** done. NPMI coherence (own implementation and a gensim `c_npmi` cross-check) is part of the main evaluation.
   - **Topic labelling with an LLM:** not completed yet. It was cut to protect the core pipeline, and it is the natural next step.

## Compute Access
  - **Primary compute:** each team member's own laptop (CPU, or Apple MPS / CUDA where available). Everything except the embeddings runs locally. `src/features.py` picks CUDA, MPS or CPU automatically.
  - **Fallback Compute:** Google Colab free tier for sentence embeddings. The results are cached to the shared Drive folder, and everyone else downloads them (see `DATA_STORAGE.md`).
  - **Shared files:** large files such as the cleaned corpus and the embedding caches live on the team Drive, not in git. Download `embeddings_all-MiniLM-L6-v2.npy`, `embeddings_all-mpnet-base-v2.npy`, and their matching `*_ids.npy` files from the shared Drive folder into `data/interim/embeddings/` (see `DATA_STORAGE.md` for the link and loading instructions).
  
## Team and roles

| Person | Main role | Owns |
| --- | --- | --- |
| Wojtek | Team Lead | Repo and branches, task board, tracking wrapper, final integration and slides |
| Arek | Data Engineer / Modeler | Data download and cleaning, train/val/test split, embeddings, approach A (UMAP + HDBSCAN) |
| Michal R | Modeler | Classical baselines (TF-IDF + LDA / k-means), approach B (second encoder) |
| Michal S | Analyst | Evaluation metrics, model comparison, error analysis, interpretability |
| Oliwier Arent | Analyst / Communicator | EDA notebook, topic trend plots |

Everyone helps wherever needed; the roles say who is responsible for what.

## Project documentation

- [`CONTRIBUTING.md`](CONTRIBUTING.md): how we work together. Branches and their naming, how to open a pull request and who reviews it, rules for notebooks and seeds, which files must never be committed, and the deadlines (gates).
- [`MLFLOW_TRACKING.md`](MLFLOW_TRACKING.md): how we log experiments. How runs are recorded with `src/tracking.py`, which run logs are committed, the shared names of metrics and parameters, how to open the MLflow UI and how to build the comparison table with `src/compare.py`.
- [`TOPIC_EXPORT_REPORTS.md`](TOPIC_EXPORT_REPORTS.md): the shared output format of every final topic model. Each method writes `reports/topics_<method>.csv` (the topic of every paper) and `reports/topic_keywords_<method>.json` (each topic's top words), so the evaluation and the trend analysis can read all methods the same way.
- [`DATA_STORAGE.md`](DATA_STORAGE.md): how to get the data and which larger files, the cleaned corpus and the cached embeddings, are on the shared Drive instead git, covers the setup commands and how to generate the sentence embeddings.

## Git workflow

`main` changes only by a pull request from `develop` at the end of the project. Work on your own branches and open pull requests into `develop` with one review. Logic lives in `src/`; notebooks only call it. Never commit `data/raw/`, `data/interim/` or `models/`. Details are in [`CONTRIBUTING.md`](CONTRIBUTING.md).
