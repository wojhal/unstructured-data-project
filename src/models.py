
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans


def fit_lda(texts, k):
    """Fit an LDA model and return topic keywords and document labels."""

    vectorizer = CountVectorizer(
        stop_words="english",
        max_df=0.85,
        min_df=5,
        max_features=8000
    )

    X = vectorizer.fit_transform(texts)
    vocabulary = vectorizer.get_feature_names_out()

    model = LatentDirichletAllocation(
        n_components=k,
        random_state=42,
        learning_method="batch",
        max_iter=15,
        n_jobs=-1
    )

    topic_probabilities = model.fit_transform(X)
    labels = topic_probabilities.argmax(axis=1)

    topics_words = {}

    for topic_id, weights in enumerate(model.components_):
        top_indices = weights.argsort()[-5:][::-1]
        topics_words[topic_id] = vocabulary[top_indices].tolist()

    return topics_words, labels


def fit_kmeans_tfidf(texts, k):
    """Fit a TF-IDF KMeans model and return topic keywords and document labels."""

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.85,
        min_df=5,
        max_features=8000
    )

    X = vectorizer.fit_transform(texts)
    vocabulary = vectorizer.get_feature_names_out()

    model = KMeans(
        n_clusters=k,
        random_state=42
    )

    labels = model.fit_predict(X)

    topics_words = {}

    for topic_id, centroid in enumerate(model.cluster_centers_):
        top_indices = centroid.argsort()[-5:][::-1]
        topics_words[topic_id] = vocabulary[top_indices].tolist()

    return topics_words, labels
