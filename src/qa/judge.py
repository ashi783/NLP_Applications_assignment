"""LLM-as-a-Judge evaluation for Pipeline B: Faithfulness and Answer Relevance.

Faithfulness (groundedness), with claim decomposition then verification, as in RAGAS:
    1. the judge rewrites the answer as standalone atomic claims
    2. the judge marks each claim SUPPORTED / NOT SUPPORTED by the retrieved context only
    faithfulness = supported claims / total claims, in [0, 1]
  An "Unanswerable" reply makes one implicit claim, "the context does not contain the
  answer". The judge checks that claim against the context, so a model that abstains
  when the answer was right there is NOT rewarded for safety.

Answer Relevance is measured independently of the context: the judge sees only the
question and the answer.
    a) reverse-question similarity (RAGAS): the judge writes N questions that the answer
       would answer; we take the mean cosine similarity to the real question. A fluent
       answer that drifts off-topic produces drifting questions, so the score falls.
       Evasive or non-committal answers score 0.
    b) rubric score 1-5 with explicit penalties for missing the core question and for
       redundant or circular phrasing (which the embedding score can't see).
    answer_relevance = 0.5 * a + 0.5 * (b - 1) / 4, in [0, 1]
  Not defined for "Unanswerable" replies, which are scored by abstention accuracy instead.
"""
from __future__ import annotations

import math

import numpy as np

# ----------------------------------------------------------------------------- prompts
CLAIMS_PROMPT = """You split answers into atomic factual claims.
Given a QUESTION and an ANSWER, rewrite the answer as a list of short, standalone factual
statements. Each statement must be understandable without the question (resolve pronouns
and include the subject from the question). A short answer such as "1066" becomes one claim
such as "The Normans conquered England in 1066".
Return JSON only: {"claims": ["...", "..."]}"""

VERIFY_PROMPT = """You are a strict fact-checking judge.
For each CLAIM decide whether it is directly supported by the CONTEXT.
Use ONLY the context. Do not use your own knowledge. A claim that is plausible or true in
the real world but not stated in (or entailed by) the context is NOT supported.
Return JSON only: {"verdicts": [{"claim": "...", "supported": true or false, "reason": "short"}]}"""

ABSTAIN_PROMPT = """You are a strict judge.
Decide whether the CONTEXT contains enough information to answer the QUESTION.
Return JSON only: {"answer_in_context": true or false, "reason": "short"}"""

REVERSE_Q_PROMPT = """Read the ANSWER and write {n} different questions that this answer
would be a direct response to. Also say whether the answer is noncommittal (evasive, vague,
"I don't know", or does not commit to any content).
Return JSON only: {{"questions": ["...", "..."], "noncommittal": true or false}}"""

RUBRIC_PROMPT = """You grade how well an ANSWER addresses a user's QUESTION. You are not
checking factual correctness, only whether the answer responds to what was asked.
Score 1-5:
5 = directly and fully answers the core question, concise, no filler
4 = answers the core question with minor extra or missing detail
3 = partially answers, or answers with noticeable padding or repetition
2 = mostly misses the core question (e.g. fluent but about a related topic)
1 = does not address the question at all, or merely restates the question (circular)
Penalise redundant, repetitive or circular phrasing even when the answer is fluent.
Return JSON only: {"score": 1-5, "addresses_core_question": true or false,
"redundant_or_circular": true or false, "reason": "short"}"""


def _msgs(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _get_list(out, key: str) -> list:
    """Defensive accessor: judges sometimes return a bare list, a scalar, or a dict of dicts."""
    val = out.get(key, []) if isinstance(out, dict) else out
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, dict):
        return list(val.values())
    return [val]


def _as_bool(v) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in {"true", "yes", "1", "supported"}


# ----------------------------------------------------------------------------- faithfulness
def extract_claims(judge, question: str, answer: str) -> list[str]:
    out = judge.chat_json(_msgs(CLAIMS_PROMPT, f"QUESTION: {question}\nANSWER: {answer}"), {})
    return [str(c).strip() for c in _get_list(out, "claims") if str(c).strip()]


def verify_claims(judge, claims: list[str], context: str) -> list[dict]:
    listing = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    out = judge.chat_json(_msgs(VERIFY_PROMPT, f"CONTEXT:\n{context}\n\nCLAIMS:\n{listing}"), {})
    verdicts = _get_list(out, "verdicts")
    # align by position; a missing verdict counts as unsupported (conservative)
    result = []
    for i, c in enumerate(claims):
        v = verdicts[i] if i < len(verdicts) and isinstance(verdicts[i], dict) else {}
        result.append({"claim": c, "supported": _as_bool(v.get("supported", False)),
                       "reason": str(v.get("reason", ""))})
    return result


def faithfulness(judge, question: str, answer: str, context: str, abstained: bool) -> dict:
    if abstained:
        out = judge.chat_json(_msgs(ABSTAIN_PROMPT, f"CONTEXT:\n{context}\n\nQUESTION: {question}"), {})
        in_ctx = _as_bool(out.get("answer_in_context", False) if isinstance(out, dict) else out)
        return {"faithfulness": 0.0 if in_ctx else 1.0, "n_claims": 1,
                "n_supported": 0 if in_ctx else 1,
                "verdicts": [{"claim": "The context does not contain the answer.",
                              "supported": not in_ctx, "reason": out.get("reason", "") if isinstance(out, dict) else ""}]}
    claims = extract_claims(judge, question, answer)
    if not claims:  # judge failed to decompose (common for one-word answers): treat the
        claims = [f"The answer to the question '{question}' is: {answer}"]  # QA pair as one claim
    verdicts = verify_claims(judge, claims, context)
    n_sup = sum(v["supported"] for v in verdicts)
    return {"faithfulness": n_sup / len(verdicts), "n_claims": len(verdicts),
            "n_supported": n_sup, "verdicts": verdicts}


# ----------------------------------------------------------------------------- relevance
def reverse_question_similarity(judge, embed_fn, question: str, answer: str, n: int = 3) -> dict:
    out = judge.chat_json(_msgs(REVERSE_Q_PROMPT.format(n=n), f"ANSWER: {answer}"), {})
    qs = [str(q) for q in _get_list(out, "questions") if str(q).strip()][:n]
    noncommittal = _as_bool(out.get("noncommittal", False)) if isinstance(out, dict) else False
    if not qs:
        return {"reverse_sim": 0.0, "generated_questions": [], "noncommittal": noncommittal}
    vecs = embed_fn([question] + qs)  # L2-normalised embeddings -> dot product = cosine
    sim = float(np.mean(vecs[1:] @ vecs[0]))
    return {"reverse_sim": 0.0 if noncommittal else max(sim, 0.0),
            "generated_questions": qs, "noncommittal": noncommittal}


def rubric_relevance(judge, question: str, answer: str) -> dict:
    out = judge.chat_json(_msgs(RUBRIC_PROMPT, f"QUESTION: {question}\nANSWER: {answer}"), {})
    out = out if isinstance(out, dict) else {}
    try:
        score = min(5, max(1, int(round(float(out.get("score", 1))))))
    except (TypeError, ValueError):
        score = 1
    return {"rubric_score": score,
            "addresses_core_question": _as_bool(out.get("addresses_core_question", False)),
            "redundant_or_circular": _as_bool(out.get("redundant_or_circular", False)),
            "rubric_reason": str(out.get("reason", ""))}


def answer_relevance(judge, embed_fn, question: str, answer: str, abstained: bool, n: int = 3) -> dict:
    if abstained:
        return {"answer_relevance": float("nan"), "reverse_sim": float("nan"),
                "rubric_score": float("nan"), "generated_questions": [], "noncommittal": False,
                "addresses_core_question": None, "redundant_or_circular": None, "rubric_reason": ""}
    rq = reverse_question_similarity(judge, embed_fn, question, answer, n)
    rb = rubric_relevance(judge, question, answer)
    combined = 0.5 * rq["reverse_sim"] + 0.5 * (rb["rubric_score"] - 1) / 4
    return {"answer_relevance": combined, **rq, **rb}


def nanmean(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")
