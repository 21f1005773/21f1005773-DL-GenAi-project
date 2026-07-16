"""Shared helpers for preprocessing, embeddings, and evaluation."""

import re
import numpy as np
import pandas as pd

OPTION_COLUMNS = ["A", "B", "C", "D", "E"]


def load_mcq_data(path: str, option_columns=OPTION_COLUMNS) -> pd.DataFrame:
    """Load an MCQ dataset (prompt + option columns [+ answer]).

    Drops rows with a missing prompt (unusable) and fills missing
    option text with an empty string so downstream vectorizers don't choke.
    """
    df = pd.read_csv(path)
    df = df.dropna(subset=["prompt"]).reset_index(drop=True)
    for col in option_columns:
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return clean_text(text).split()


def average_precision_at_k(ranked_labels: list, true_label, k: int = 3) -> float:
    """Average precision for a single query, MCQ-style (one relevant label)."""
    for rank, label in enumerate(ranked_labels[:k], start=1):
        if label == true_label:
            return 1.0 / rank
    return 0.0


def mean_average_precision_at_k(all_ranked_labels: list[list], true_labels: list, k: int = 3) -> float:
    """mAP@k across queries. `all_ranked_labels[i]` is query i's predictions,
    best guess first; `true_labels[i]` is the single correct answer."""
    scores = [
        average_precision_at_k(ranked, truth, k=k)
        for ranked, truth in zip(all_ranked_labels, true_labels)
    ]
    return float(np.mean(scores))
