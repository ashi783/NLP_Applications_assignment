"""Rank-aware metrics for Pipeline A, written from scratch (no sklearn / ranx / evaluate).

Every metric works on a *binary relevance vector* per question:
    rels = [0, 1, 0, 0, ...]   # rels[i] = 1 if the candidate at rank i+1 is a correct answer

How a candidate becomes "relevant" is decided once, in `relevance_vector`:
  * answerable question  -> a non-empty span that matches a reference answer
        mode="em": Exact Match after SQuAD normalisation (strict, the default)
        mode="f1": token F1 >= f1_threshold (lenient, credits near-miss boundaries)
  * unanswerable question -> only the special NO_ANSWER candidate ("") is relevant

Two definitional choices, stated up front because both differ from textbook IR:
  * Recall@K is computed as Hit@K (a.k.a. Success@K): 1 if ANY relevant candidate is in the
    top K. SQuAD's reference spans are variants of one answer, so finding one of them is
    finding "the" answer. Classic IR recall (share of all relevant items retrieved) would
    punish a system for not also listing every paraphrase of the same answer.
  * MAP is reported with two normalisers R (see `average_precision`):
      MAP (R = relevant retrieved)      rewards ranking whatever was found high
      MAP (R = distinct gold answers)   classic IR, also charges for gold variants never retrieved
"""
from __future__ import annotations

from typing import Iterable, Sequence

from .text_norm import NO_ANSWER, exact_match, max_over_golds, normalize_answer, token_f1


# ----------------------------------------------------------------------------- relevance
def is_relevant(candidate: str, golds: list[str], is_impossible: bool,
                mode: str = "em", f1_threshold: float = 0.5) -> int:
    if is_impossible:
        return int(candidate.strip() == NO_ANSWER)
    if candidate.strip() == NO_ANSWER:
        return 0
    if mode == "em":
        return int(max_over_golds(exact_match, candidate, golds) == 1.0)
    if mode == "f1":
        return int(max_over_golds(token_f1, candidate, golds) >= f1_threshold)
    raise ValueError(f"unknown relevance mode {mode!r}")


def relevance_vector(candidates: Sequence[str], golds: list[str], is_impossible: bool,
                     mode: str = "em", f1_threshold: float = 0.5) -> list[int]:
    return [is_relevant(c, golds, is_impossible, mode, f1_threshold) for c in candidates]


# ----------------------------------------------------------------------------- per-question
def recall_at_k(rels: Sequence[int], k: int) -> float:
    """Hit@K: 1 if at least one correct answer is in the top k, else 0.

    In extractive QA every question has one "answer" to find (the reference spans are
    variants of the same answer), so Recall@K is the fraction of questions whose answer
    is recovered within the top-K candidates (a.k.a. Hit@K / Success@K)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return float(any(rels[:k]))


def reciprocal_rank(rels: Sequence[int], k: int | None = None) -> float:
    """1 / rank of the first correct candidate (0 if none in the top k)."""
    for i, r in enumerate(rels[:k] if k else rels):
        if r:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(rels: Sequence[int], k: int) -> float:
    return sum(rels[:k]) / k


def average_precision(rels: Sequence[int], k: int | None = None,
                      n_relevant: int | None = None) -> float:
    """AP@k = (1/R) * sum_{i<=k, rel_i=1} Precision@i

    R (the normaliser) defaults to the number of relevant candidates found in the
    list. Pass `n_relevant` to normalise by the known number of relevant answers instead
    (classic IR AP, which also charges for relevant answers that were never retrieved).
    R is never below the hits actually found, so AP stays in [0, 1] even when lenient
    matching credits more candidates than there are distinct gold answers.
    With exactly one relevant candidate AP == RR, so MAP only differs from MRR when
    several candidates are correct (e.g. "Normandy" and "in Normandy" under F1 mode).
    """
    rels = list(rels[:k] if k else rels)
    hits, score = 0, 0.0
    for i, r in enumerate(rels):
        if r:
            hits += 1
            score += hits / (i + 1)
    denom = hits if n_relevant is None else max(n_relevant, hits)
    return score / denom if denom else 0.0


def n_gold_answers(golds: list[str], is_impossible: bool) -> int:
    """Known number of relevant answers for a question: its distinct normalised gold
    spans, or 1 ([NO_ANSWER]) for an unanswerable question."""
    if is_impossible:
        return 1
    return max(1, len({normalize_answer(g) for g in golds}))


# ----------------------------------------------------------------------------- corpus level
def _mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def mean_recall_at_k(all_rels: Sequence[Sequence[int]], k: int) -> float:
    return _mean(recall_at_k(r, k) for r in all_rels)


def mean_reciprocal_rank(all_rels: Sequence[Sequence[int]], k: int | None = None) -> float:
    return _mean(reciprocal_rank(r, k) for r in all_rels)


def mean_average_precision(all_rels: Sequence[Sequence[int]], k: int | None = None,
                           n_relevant: Sequence[int] | None = None) -> float:
    if n_relevant is None:
        return _mean(average_precision(r, k) for r in all_rels)
    return _mean(average_precision(r, k, n) for r, n in zip(all_rels, n_relevant))


def evaluate_rankings(all_rels: Sequence[Sequence[int]], ks: Iterable[int] = range(1, 11),
                      k_max: int = 10, n_relevant: Sequence[int] | None = None) -> dict:
    """All Pipeline A metrics in one dict: Recall@k (= Hit@k) for each k, MRR@k_max,
    MAP@k_max (R = relevant retrieved) and, if `n_relevant` is given,
    MAP@k_max (R = known relevant answers)."""
    out = {f"Recall@{k}": mean_recall_at_k(all_rels, k) for k in ks}
    out[f"MRR@{k_max}"] = mean_reciprocal_rank(all_rels, k_max)
    out[f"MAP@{k_max}"] = mean_average_precision(all_rels, k_max)
    if n_relevant is not None:
        out[f"MAP@{k_max} (R=gold answers)"] = mean_average_precision(all_rels, k_max, n_relevant)
    out["n_questions"] = len(all_rels)
    return out
