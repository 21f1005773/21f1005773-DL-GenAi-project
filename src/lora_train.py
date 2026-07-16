"""LoRA fine-tuning setup for the MCQ task."""

import numpy as np
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForMultipleChoice

from utils import OPTION_COLUMNS


def build_lora_model(model_name: str = "bert-base-uncased", r: int = 8,
                      lora_alpha: int = 16, lora_dropout: float = 0.1):
    """Wrap a pretrained multiple-choice model with LoRA adapters on the
    attention query/value projections, freezing all base weights.

    LoRA fine-tunes two small low-rank matrices per target layer instead of
    the full weight matrix, so far less GPU memory and far fewer trainable
    parameters are needed than full fine-tuning — the standard tradeoff
    is a small quality gap in exchange for large compute/memory savings.
    """
    base_model = AutoModelForMultipleChoice.from_pretrained(model_name)
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["query", "value"],
        bias="none",
    )
    return get_peft_model(base_model, lora_config)


def topk_predictions(logits: np.ndarray, k: int = 3, option_columns=OPTION_COLUMNS) -> list[list[str]]:
    """Sort each row's option logits descending and return the top-k labels."""
    order = np.argsort(logits, axis=1)[:, ::-1]
    return [[option_columns[i] for i in row[:k]] for row in order]
