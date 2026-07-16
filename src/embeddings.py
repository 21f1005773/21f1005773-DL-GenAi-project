"""Baseline embedding methods: TF-IDF and Word2Vec, plus prompt-vs-option
cosine similarity ranking for the MCQ task."""

import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import OPTION_COLUMNS, tokenize


def fit_tfidf(corpus: list[str]) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer()
    vectorizer.fit(corpus)
    return vectorizer


def train_word2vec(tokenized_corpus: list[list[str]], vector_size: int = 100, window: int = 5,
                    min_count: int = 1, epochs: int = 20) -> Word2Vec:
    return Word2Vec(
        sentences=tokenized_corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs,
    )


def word2vec_embed(tokens: list[str], model: Word2Vec) -> np.ndarray:
    """Average the embeddings of in-vocabulary tokens; zero vector if none match."""
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)


def rank_options_tfidf(row, vectorizer: TfidfVectorizer, option_columns=OPTION_COLUMNS) -> list[str]:
    """Rank option columns by TF-IDF cosine similarity to the prompt, best first."""
    prompt_vec = vectorizer.transform([row["prompt"]])
    option_vecs = vectorizer.transform([row[c] for c in option_columns])
    sims = cosine_similarity(prompt_vec, option_vecs)[0]
    order = np.argsort(sims)[::-1]
    return [option_columns[i] for i in order]


def rank_options_word2vec(row, model: Word2Vec, option_columns=OPTION_COLUMNS) -> list[str]:
    """Rank option columns by Word2Vec cosine similarity to the prompt, best first."""
    prompt_vec = word2vec_embed(tokenize(row["prompt"]), model).reshape(1, -1)
    option_vecs = np.stack([word2vec_embed(tokenize(row[c]), model) for c in option_columns])
    sims = cosine_similarity(prompt_vec, option_vecs)[0]
    order = np.argsort(sims)[::-1]
    return [option_columns[i] for i in order]
