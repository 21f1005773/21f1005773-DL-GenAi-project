# DL & GenAI Project (tentative title)

**Name:** _TODO_
**ID:** 21f1005773

| Platform | Identifier |
|---|---|
| GitHub repo | 21f1005773-dl-genai-project |
| Kaggle notebook | DL-21f1005773-notebook-t22026 |
| W&B project | 21f1005773-t22026 |

Individual project for the Deep Learning & Generative AI course
(Diploma Level, BS in Data Science and Applications). MCQ-style
task using embeddings, transformers, RAG, and LoRA fine-tuning,
evaluated via Kaggle leaderboard + report + viva.

## Repo structure

```
notebooks/   milestone and final notebooks
src/         train.py, inference.py, utils.py
reports/     milestone and final reports
models/      trained model artifacts (gitignored, kept locally / on Kaggle Hub)
data/        raw / processed data (gitignored)
requirements.txt
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Branching workflow (mandatory)

- `main` always holds the latest working notebook, final train/inference
  scripts, and updated reports.
- Every milestone gets its own branch (`milestone-1`, `milestone-2`, ...),
  created from `main`, merged back in when the milestone is complete.
- Milestone branches are never deleted after merging.

```bash
git checkout main
git pull origin main
git checkout -b milestone-N
# ... work, commit ...
git push origin milestone-N
# after completion:
git checkout main
git merge milestone-N
git push origin main
```

## Milestones

| Branch | Scope |
|---|---|
| milestone-1 | Text cleaning, tokenization, TF-IDF/Word2Vec embeddings, cosine similarity, mAP@3 |
| milestone-2 | HF transformers/datasets, BERT/RoBERTa embeddings, zero-shot classification |
| milestone-3 | RAG pipeline: vector DB retrieval + context-augmented prompting |
| milestone-4 | MCQ data formatting, LoRA fine-tuning |
| milestone-5 | Logit extraction, ensembling |
| final | Best Kaggle submission, report, optional deployment |
