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
    # phrasings seen in the Colab run and close variants
    assert is_unanswerable("There is no information in the passages about the number of years.")
    assert is_unanswerable("The passages do not specify the date.")
    assert is_unanswerable("The provided context doesn't mention it.")
    assert is_unanswerable("It is not mentioned in the context.")
    assert is_unanswerable("I cannot find this in the passages.")
    assert is_unanswerable("The answer is Unanswerable.")
    # real answers that must NOT be read as abstentions
    for real in ("No oxygen.", "None of the above treaties.", "Nothing was found until 1920.",
                 "Not until 1066.", "There is no limit on the number of terms."):
        assert not is_unanswerable(real), real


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


def test_map_with_known_gold_answers():
    from qa.rank_metrics import mean_average_precision, n_gold_answers
    assert n_gold_answers(["Normandy", "normandy", "in Normandy"], False) == 2
    assert n_gold_answers([], True) == 1
    # one of two gold variants found at rank 1: AP = 1 (found-only) vs 0.5 (known golds)
    assert average_precision([1, 0, 0]) == 1.0
    assert average_precision([1, 0, 0], n_relevant=2) == 0.5
    # lenient matching may credit more candidates than golds: AP stays <= 1
    assert average_precision([1, 1, 1], n_relevant=1) == 1.0
    assert math.isclose(mean_average_precision([[1, 0], [0, 1]], n_relevant=[2, 1]), (0.5 + 0.5) / 2)
    m = evaluate_rankings([[1, 0, 0]], ks=[1], k_max=3, n_relevant=[2])
    assert m["MAP@3"] == 1.0 and m["MAP@3 (R=gold answers)"] == 0.5


def test_normalize_host():
    from qa.llm import normalize_host
    assert normalize_host("0.0.0.0:11434") == "http://localhost:11434"
    assert normalize_host("http://localhost:11434/") == "http://localhost:11434"
    assert normalize_host("127.0.0.1") == "http://127.0.0.1:11434"
    assert normalize_host(":11500") == "http://localhost:11500"
    assert normalize_host("") == "http://localhost:11434"
    assert normalize_host("https://myhost:8080") == "https://myhost:8080"


class _FakeJudge:
    """Returns canned replies in order, to test how judge.py handles them."""
    def __init__(self, *replies):
        self.replies = list(replies)

    def chat(self, messages, json_mode=False):
        return self.replies.pop(0)

    def chat_json(self, messages, default=None):
        from qa.llm import parse_json
        return parse_json(self.chat(messages, True), default)


def test_judge_failures_are_nan_not_scores():
    from qa.judge import answer_relevance, faithfulness
    # unparseable abstention verdict -> NaN (used to score 1.0)
    f = faithfulness(_FakeJudge("garbage"), "q", "Unanswerable", "ctx", abstained=True)
    assert math.isnan(f["faithfulness"]) and f["judge_failed"]
    ok = faithfulness(_FakeJudge('{"answer_in_context": false}'), "q", "Unanswerable", "ctx", abstained=True)
    assert ok["faithfulness"] == 1.0
    bad = faithfulness(_FakeJudge('{"answer_in_context": true}'), "q", "Unanswerable", "ctx", abstained=True)
    assert bad["faithfulness"] == 0.0
    # claims extracted but the verification reply is unusable -> NaN
    f = faithfulness(_FakeJudge('{"claims": ["a"]}', "nope"), "q", "a", "ctx", abstained=False)
    assert math.isnan(f["faithfulness"])
    f = faithfulness(_FakeJudge('{"claims": ["a", "b"]}', '{"verdicts": [{"supported": true}, {"supported": false}]}'),
                     "q", "a", "ctx", abstained=False)
    assert f["faithfulness"] == 0.5
    # rubric unparseable -> NaN rubric and NaN combined (used to silently score 1/5)
    import numpy as np
    emb = lambda texts: np.eye(len(texts), 4)[:, :4] * 0 + np.array([1.0, 0, 0, 0])
    r = answer_relevance(_FakeJudge('{"questions": ["q1"], "noncommittal": false}', "garbage"),
                         emb, "q", "a", abstained=False, n=1)
    assert math.isnan(r["rubric_score"]) and math.isnan(r["answer_relevance"])
    assert math.isclose(r["reverse_sim"], 1.0)
    r = answer_relevance(_FakeJudge('{"questions": ["q1"], "noncommittal": false}', '{"score": 5}'),
                         emb, "q", "a", abstained=False, n=1)
    assert r["rubric_score"] == 5 and math.isclose(r["answer_relevance"], 1.0)
    # no JSON mode: "4\n\nreason..." is read as 4
    from qa.judge import rubric_relevance
    assert rubric_relevance(_FakeJudge("4\n\nThe answer is direct."), "q", "a")["rubric_score"] == 4
    assert rubric_relevance(_FakeJudge("**Score: 2** it drifts"), "q", "a")["rubric_score"] == 2
    assert math.isnan(rubric_relevance(_FakeJudge("I think it is fine"), "q", "a")["rubric_score"])


def test_rag_prompt_variants():
    from qa.rag import UNANSWERABLE, build_messages
    v1 = build_messages("Q?", "CTX", "v1")
    assert len(v1) == 2 and "CTX" in v1[-1]["content"]
    v2 = build_messages("Q?", "CTX", "v2")
    assert v2[0]["role"] == "system" and v2[-1]["role"] == "user" and "Q?" in v2[-1]["content"]
    assert any(m["role"] == "assistant" and m["content"] == UNANSWERABLE for m in v2)
