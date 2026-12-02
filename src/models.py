
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans

SEED = 42
TOP_N_WORDS = 10


class TopicPredictor:
    """Fitted vectorizer + predict method returns one topic id per text."""

    def __init__(self, vectorizer, model, kind):
        self.vectorizer = vectorizer
        self.model = model
        self.kind = kind

    def predict(self, texts):
        X = self.vectorizer.transform(texts)
        if self.kind == "lda":
            return self.model.transform(X).argmax(axis=1)
        return self.model.predict(X)

    def features(self, texts):
        return self.vectorizer.transform(texts)


# function to return n top words, reusable for different models

def top_words(weight_rows, vocabulary, top_n):
    topics_words = {}
    for topic_id, centroid in enumerate(weight_rows):
        top_indices = centroid.argsort()[-top_n:][::-1]
        topics_words[topic_id] = vocabulary[top_indices].tolist()
    return topics_words

# Both functions are fitted on the TRAIN split only. They return a predictor
# so the same fitted model can label validation and test documents:
#
#    topics_words, train_labels, predictor = fit_lda(train_texts, k=20)
#    val_labels = predictor.predict(val_texts)

def fit_lda(texts, k, top_n=TOP_N_WORDS):
    """Fit an LDA model. Return topics keywords, document labels, predictor"""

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

    topics_words = top_words(model.components_, vocabulary, top_n)

    return topics_words, labels, TopicPredictor(vectorizer, model, "lda")


def fit_kmeans_tfidf(texts, k, top_n=TOP_N_WORDS):
    """Fit a TF-IDF KMeans model. Return topics keywords, document labels, predictor"""

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.85,
        min_df=5,
        max_features=8000
    )

    X = vectorizer.fit_transform(texts)
    vocabulary = vectorizer.get_feature_names_out()
    # n_init=10 so every version of KMeans returns the same
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    topics_words = {}

    topics_words = top_words(model.cluster_centers_, vocabulary, top_n)

    return topics_words, labels, TopicPredictor(vectorizer, model, "kmeans")
