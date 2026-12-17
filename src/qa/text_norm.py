"""Answer normalisation, Exact Match and token F1 (same rules as the official SQuAD v2 script)."""
from __future__ import annotations

import collections
import re
import string

NO_ANSWER = ""  # SQuAD v2 convention: the empty string means "no answer"

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    """Lower-case, drop punctuation and articles, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:  # one of them is "no answer": F1 is 1 only if both are
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def max_over_golds(fn, pred: str, golds: list[str]) -> float:
    """SQuAD scores a prediction against its best-matching reference answer."""
    golds = golds or [NO_ANSWER]
    return max(fn(pred, g) for g in golds)


def unique_golds(golds: list[str]) -> list[str]:
    """Distinct reference answers after normalisation (annotators often repeat the same span)."""
    seen, out = set(), []
    for g in golds:
        n = normalize_answer(g)
        if n not in seen:
            seen.add(n)
            out.append(g)
    return out
