## How to obtain the data:

The raw file is about 5.7 GB and is **not stored in git**. Every team member downloads it once if reproducing from scratch:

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

The team Drive holds the large files that do not fit in git: the full cleaned corpus `arxiv_cs_lg_2018.parquet` and the cached embeddings. Everything in it is a derived file that can be rebuilt from the raw data. The raw 5.7 GB arXiv file is not on the Drive.

Subset used in the project: category `cs.LG`, papers first submitted in 2018 or later (not the update date). Process of choosing it is stored in `notebooks/00_full_arxiv_EDA.ipynb`.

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
     --cache-dir "/content/drive/MyDrive/unstructured-data-project" \
     --batch-size 256 \
     --chunk-size 25000
   ```
   If the session is interrupted, run the same command again. It resumes from the saved chunks.
4. For Approach B and encoder tuning, reuse the same command with `--model all-mpnet-base-v2` (already computed and cached on the shared Drive) or `--model allenai-specter`.
5. Locally, download the cached embedding pairs from the shared Drive folder and place them in `data/interim/embeddings/` (never commit them to git):
   - **MiniLM (384D, float32):** `embeddings_all-MiniLM-L6-v2.npy` and `embeddings_all-MiniLM-L6-v2_ids.npy`
   - **MPNet (768D, float32):** `embeddings_all-mpnet-base-v2.npy` and `embeddings_all-mpnet-base-v2_ids.npy`

   Both caches are aligned 1:1 with `load_with_splits()` (276,155 rows). Load either model with `load_cached_embeddings(model_name=...)` from `src/features.py` (for example, `load_cached_embeddings("all-mpnet-base-v2")`).