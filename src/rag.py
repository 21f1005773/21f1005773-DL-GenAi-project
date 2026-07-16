"""Minimal RAG pipeline: embed a passage collection into a FAISS index,
retrieve top-k relevant passages for a query, and augment a prompt with them."""

import faiss
import numpy as np

from transformer_embeddings import encode


def build_index(passages: list[str], tokenizer, model) -> faiss.Index:
    """L2-normalized embeddings + inner product = cosine similarity search."""
    vectors = encode(passages, tokenizer, model).astype("float32")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(query: str, index: faiss.Index, passages: list[str], tokenizer, model, k: int = 2):
    """Return the top-k (passage, score) pairs for the query."""
    query_vec = encode([query], tokenizer, model).astype("float32")
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, k)
    return [(passages[i], float(score)) for i, score in zip(indices[0], scores[0])]


def augment_prompt(prompt: str, retrieved: list[tuple[str, float]]) -> str:
    context = " ".join(passage for passage, _score in retrieved)
    return f"Context: {context}\nQuestion: {prompt}"
