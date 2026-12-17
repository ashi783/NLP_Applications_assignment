"""Hand-checked unit tests for the from-scratch metrics. Run: python -m pytest -q"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qa.analysis import diminishing_returns_k, expected_calibration_error, marginal_gains  # noqa: E402
from qa.rag import is_unanswerable  # noqa: E402
from qa.rank_metrics import (average_precision, evaluate_rankings, recall_at_k,  # noqa: E402
                             reciprocal_rank, relevance_vector)
from qa.text_norm import exact_match, normalize_answer, token_f1, unique_golds  # noqa: E402


def test_normalize_and_em_f1():
    assert normalize_answer("The  Normans!") == "normans"
    assert exact_match("in the 10th century", "10th century") == 0.0
    assert exact_match("the 10th century", "10th century") == 1.0
    assert math.isclose(token_f1("in 10th century", "10th century"), 0.8)
    assert token_f1("", "") == 1.0 and token_f1("x", "") == 0.0
    assert unique_golds(["France", "france", "the France", "Normandy"]) == ["France", "Normandy"]


def test_relevance_vector_modes():
    cands = ["", "Normandy", "in Normandy", "France"]
    golds = ["Normandy", "Normandy"]
    assert relevance_vector(cands, golds, False, "em") == [0, 1, 0, 0]
    assert relevance_vector(cands, golds, False, "f1") == [0, 1, 1, 0]
    assert relevance_vector(cands, [], True) == [1, 0, 0, 0]


def test_recall_rr_ap():
    rels = [0, 1, 0, 1]
    assert recall_at_k(rels, 1) == 0.0 and recall_at_k(rels, 2) == 1.0
    assert reciprocal_rank(rels) == 0.5
    assert reciprocal_rank(rels, k=1) == 0.0
    # AP = (1/2) * (1/2 + 2/4) = 0.5
    assert math.isclose(average_precision(rels), 0.5)
    # classic IR normalisation with 3 relevant items in total: (1/2 + 2/4) / 3
    assert math.isclose(average_precision(rels, n_relevant=3), 1 / 3)
    assert average_precision([0, 0, 0]) == 0.0
    # single relevant item -> AP == RR
    assert average_precision([0, 0, 1]) == reciprocal_rank([0, 0, 1]) == 1 / 3


def test_evaluate_rankings():
    all_rels = [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]]
    m = evaluate_rankings(all_rels, ks=[1, 2, 3], k_max=3)
    assert m["Recall@1"] == 0.25 and m["Recall@2"] == 0.5 and m["Recall@3"] == 0.75
    assert math.isclose(m["MRR@3"], (1 + 0.5 + 0 + 1 / 3) / 4)
    assert math.isclose(m["MAP@3"], m["MRR@3"])  # one relevant per question


def test_diminishing_returns_and_ece():
    r = {1: 0.60, 2: 0.75, 3: 0.82, 4: 0.85, 5: 0.855, 6: 0.858, 7: 0.86}
    g = marginal_gains(r)
    assert math.isclose(g[2], 0.15)
    dr = diminishing_returns_k(r, min_gain=0.01, coverage=0.95)
    assert dr["gain_rule_k"] == 4      # after K=4 every step adds < 1pp
    assert dr["coverage_rule_k"] == 3  # 0.82 >= 0.95 * 0.86 = 0.817
    assert math.isclose(expected_calibration_error([0.9, 0.9], [1, 1]), 0.1)


def test_unanswerable_parser():
    assert is_unanswerable("Unanswerable")
    assert is_unanswerable("unanswerable.")
    assert is_unanswerable("The context does not mention the date.")
    assert not is_unanswerable("In 1066.")


def test_judge_parsing_is_defensive():
    from qa.judge import _as_bool, _get_list
    from qa.llm import parse_json
    assert _get_list({"claims": 1}, "claims") == [1]
    assert _get_list({"claims": None}, "claims") == []
    assert _get_list(["a", "b"], "claims") == ["a", "b"]
    assert _get_list({"verdicts": {"1": {"supported": True}}}, "verdicts") == [{"supported": True}]
    assert _as_bool("Yes") and not _as_bool("false") and _as_bool(True)
    assert parse_json('Sure! {"score": 4} hope that helps') == {"score": 4}
    assert parse_json("no json here", default={}) == {}
