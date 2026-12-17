"""Analysis helpers for Pipeline A: diminishing returns of K, and confidence calibration."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def marginal_gains(recall_by_k: dict[int, float]) -> dict[int, float]:
    """Delta Recall@K = Recall@K - Recall@(K-1) (Recall@0 = 0)."""
    ks = sorted(recall_by_k)
    prev, out = 0.0, {}
    for k in ks:
        out[k] = recall_by_k[k] - prev
        prev = recall_by_k[k]
    return out


def diminishing_returns_k(recall_by_k: dict[int, float], min_gain: float = 0.01,
                          coverage: float = 0.95) -> dict:
    """Two complementary definitions of "where more candidates stop paying off".

    * gain_rule:     smallest K after which every further step adds < `min_gain`
                     (default 1 percentage point) of recall.
    * coverage_rule: smallest K that already reaches `coverage` (95%) of Recall@K_max,
                     i.e. of the recall the full candidate list can ever deliver.
    """
    ks = sorted(recall_by_k)
    gains = marginal_gains(recall_by_k)
    gain_k = ks[-1]
    for k in ks:
        if all(gains[j] < min_gain for j in ks if j > k):
            gain_k = k
            break
    ceiling = recall_by_k[ks[-1]]
    cov_k = next(k for k in ks if recall_by_k[k] >= coverage * ceiling)
    return {"gain_rule_k": gain_k, "coverage_rule_k": cov_k,
            "min_gain": min_gain, "coverage": coverage, "gains": gains}


def reliability_bins(confidences: Sequence[float], correct: Sequence[int], n_bins: int = 10):
    """Equal-width confidence bins -> list of (lo, hi, n, mean_conf, accuracy)."""
    conf, corr = np.asarray(confidences, float), np.asarray(correct, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (conf >= lo) & ((conf < hi) if i < n_bins - 1 else (conf <= hi))
        n = int(mask.sum())
        rows.append((lo, hi, n,
                     float(conf[mask].mean()) if n else float("nan"),
                     float(corr[mask].mean()) if n else float("nan")))
    return rows


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[int],
                               n_bins: int = 10) -> float:
    """ECE = sum_b (n_b / N) * |accuracy_b - confidence_b|  (0 = perfectly calibrated)."""
    rows = reliability_bins(confidences, correct, n_bins)
    total = sum(r[2] for r in rows)
    return sum(r[2] / total * abs(r[4] - r[3]) for r in rows if r[2]) if total else float("nan")
