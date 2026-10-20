## Topic 2: *Topic discovery & trend analysis of scientific abstracts*

#### *Idea:* Cluster a corpus of research abstracts into topics and track how topics rise and fall over
time.

#### *Data:*
  - **Dataset Name:** arXiv Dataset
  - **Source/URL:** https://www.kaggle.com/datasets/Cornell-University/arxiv?resource=download
  - **License:** CC0: Public Domain
  - **Compliance Note:** Data is in the public domain and permits unrestricted use, modification, and redistribution for our project pipeline without requiring permission.

#### *Methods:* Sentence embeddings+clustering(k-means/HDBSCAN)+UMAPvisualisation; compare with classical LDA; temporal trend plots.

#### *Stretch:* Topic labelling with an LLM; coherence-metric evaluation.


- [ ] **GPU Access Arranged:** 
  - **Primary Compute:** [e.g., Google Colab T4/V100 / Local NVIDIA RTX 3080 / University Cluster / Kaggle Code Environment]
  - **Fallback Compute:** [e.g., CPU baseline or Google Colab Pro]