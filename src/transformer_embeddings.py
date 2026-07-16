"""Context-aware embeddings and zero-shot classification with pretrained
Hugging Face transformers (BERT/RoBERTa-family)."""

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, pipeline

from utils import OPTION_COLUMNS


def load_encoder(model_name: str = "distilbert-base-uncased"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # eager attention is required to get attention weights back via output_attentions=True;
    # the newer sdpa/flash default implementations don't expose them.
    model = AutoModel.from_pretrained(model_name, attn_implementation="eager")
    model.eval()
    return tokenizer, model


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings, ignoring padding tokens."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def encode(texts: list[str], tokenizer, model) -> np.ndarray:
    """Context-aware sentence embeddings via mean-pooled last hidden states."""
    batch = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    output = model(**batch)
    pooled = mean_pool(output.last_hidden_state, batch["attention_mask"])
    return pooled.numpy()


def rank_options_by_text(query_text: str, option_texts: list[str], option_labels: list[str],
                          tokenizer, model) -> list[str]:
    """Rank arbitrary option labels by cosine similarity of their text to query_text."""
    query_vec = encode([query_text], tokenizer, model)
    option_vecs = encode(option_texts, tokenizer, model)
    query_norm = query_vec / np.linalg.norm(query_vec, axis=1, keepdims=True)
    option_norm = option_vecs / np.linalg.norm(option_vecs, axis=1, keepdims=True)
    sims = (query_norm @ option_norm.T)[0]
    order = np.argsort(sims)[::-1]
    return [option_labels[i] for i in order]


def rank_options_transformer(row, tokenizer, model, option_columns=OPTION_COLUMNS) -> list[str]:
    """Rank options by cosine similarity of transformer embeddings to the prompt."""
    return rank_options_by_text(
        row["prompt"], [row[c] for c in option_columns], option_columns, tokenizer, model
    )


def load_zero_shot_classifier(model_name: str = "typeform/distilbert-base-uncased-mnli"):
    return pipeline("zero-shot-classification", model=model_name)


def classify_zero_shot(text: str, candidate_labels: list[str], classifier) -> dict:
    return classifier(text, candidate_labels)
