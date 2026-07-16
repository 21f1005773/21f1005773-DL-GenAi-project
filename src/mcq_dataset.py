"""MCQ data formatting for AutoModelForMultipleChoice: each example becomes
`num_choices` `str(prompt) + " [SEP] " + str(option)` strings, tokenized
side by side."""

from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from utils import OPTION_COLUMNS

LABEL_TO_INDEX = {label: i for i, label in enumerate(OPTION_COLUMNS)}


def format_choices(row: dict, option_columns=OPTION_COLUMNS) -> list[str]:
    """One row -> `num_choices` formatted strings:
    `str(prompt) + " [SEP] " + str(option)`."""
    return [str(row["prompt"]) + " [SEP] " + str(row[c]) for c in option_columns]


def preprocess_mcq_batch(examples: dict, tokenizer: PreTrainedTokenizerBase,
                          option_columns=OPTION_COLUMNS, max_length: int = 128) -> dict:
    """Flatten `str(prompt) + " [SEP] " + str(option)` strings across the
    batch, tokenize to a fixed length, then reshape back to
    (batch_size, num_choices, seq_len) — the shape AutoModelForMultipleChoice
    expects."""
    num_choices = len(option_columns)
    num_rows = len(examples["prompt"])
    flat_inputs = [
        format_choices({k: examples[k][i] for k in ["prompt", *option_columns]}, option_columns)[j]
        for i in range(num_rows)
        for j in range(num_choices)
    ]

    tokenized = tokenizer(flat_inputs, padding="max_length", truncation=True, max_length=max_length)
    result = {k: [v[i:i + num_choices] for i in range(0, len(v), num_choices)] for k, v in tokenized.items()}
    result["labels"] = [LABEL_TO_INDEX[a] for a in examples["answer"]]
    return result


@dataclass
class MultipleChoiceCollator:
    """Stacks each example's `num_choices` (already fixed-length) sequences
    into (batch_size, num_choices, seq_len)."""
    tokenizer: PreTrainedTokenizerBase

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        labels = [f.pop("labels") for f in features]
        num_choices = len(features[0]["input_ids"])

        flattened = [
            {k: v[i] for k, v in f.items()}
            for f in features
            for i in range(num_choices)
        ]
        batch = self.tokenizer.pad(flattened, padding=True, return_tensors="pt")
        batch = {k: v.view(len(features), num_choices, -1) for k, v in batch.items()}
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch
