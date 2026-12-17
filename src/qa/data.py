"""SQuAD v2.0 loading and balanced sampling (answerable vs unanswerable)."""
from __future__ import annotations

import random

import pandas as pd


def load_squad_v2(split: str = "validation") -> pd.DataFrame:
    """One row per question: id, title, context, question, golds (list[str]), is_impossible.

    We evaluate on the official *validation* split: the models we use were fine-tuned on
    the train split, so scoring on it would overstate their quality."""
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2", split=split)
    rows = []
    for ex in ds:
        golds = list(ex["answers"]["text"])
        rows.append({
            "id": ex["id"],
            "title": ex["title"],
            "context": ex["context"],
            "question": ex["question"].strip(),
            "golds": golds,
            "is_impossible": len(golds) == 0,
        })
    return pd.DataFrame(rows)


def balanced_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """n questions, half answerable and half unanswerable, reproducible with `seed`.

    SQuAD v2 validation is ~50/50 already, but balancing makes the per-group numbers
    comparable and protects small debug runs from a lopsided draw."""
    if n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    half = n // 2
    ans = df[~df.is_impossible].sample(n - half, random_state=seed)
    imp = df[df.is_impossible].sample(half, random_state=seed)
    return pd.concat([ans, imp]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def describe(df: pd.DataFrame) -> pd.DataFrame:
    """Small summary table for the notebook."""
    return pd.DataFrame({
        "questions": [len(df)],
        "answerable": [int((~df.is_impossible).sum())],
        "unanswerable": [int(df.is_impossible.sum())],
        "articles": [df.title.nunique()],
        "unique_paragraphs": [df.context.nunique()],
        "avg_context_words": [round(df.context.str.split().str.len().mean(), 1)],
    })


def set_seed(seed: int = 42) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
