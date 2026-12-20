"""Pipeline B: Retrieval-Augmented Generation with an explicit "Unanswerable" contract."""
from __future__ import annotations

import re

from .text_norm import NO_ANSWER

UNANSWERABLE = "Unanswerable"

# v1: the original zero-shot prompt (kept for comparison).
RAG_SYSTEM_PROMPT_V1 = (
    "You are a careful question-answering assistant.\n"
    "Rules:\n"
    "1. Answer ONLY with information stated in the numbered context passages. "
    "Do not use outside knowledge.\n"
    "2. If the passages do not contain the answer, reply with exactly the single word: "
    f"{UNANSWERABLE}\n"
    "3. Be concise: give the answer as a short phrase or one sentence. "
    "Do not repeat the question and do not explain your reasoning."
)

# v2 (default): SQuAD v2's unanswerable questions are adversarial. They reuse the wording of
# a real passage but change one detail (an entity, a number, a negation), so "does the
# passage look relevant?" is the wrong test. v2 asks the model to check every detail, makes
# it answer in a full sentence (which forces it to commit to the facts it relies on), and
# shows false-premise examples. The examples are fictional so they can't leak SQuAD answers.
RAG_SYSTEM_PROMPT_V2 = (
    "You are a careful question-answering assistant.\n"
    "Rules:\n"
    "1. Answer ONLY with information stated in the numbered context passages. "
    "Do not use outside knowledge.\n"
    "2. Many questions are traps: they reuse words from a passage but change one detail "
    "(a different name, date, number or place, an added 'not' or 'never'), or ask for "
    "something the passage never states. Before answering, check that EVERY detail of the "
    "question matches the passages. If any detail does not match, or the answer is not "
    f"stated, reply with exactly the single word: {UNANSWERABLE}\n"
    "3. Otherwise answer in one short sentence that directly answers the question. "
    "Do not explain your reasoning."
)

RAG_USER_TEMPLATE = "Context passages:\n{context}\n\nQuestion: {question}\nAnswer:"

_FEWSHOT_CTX = ("[1] (Lake Varnell) Lake Varnell was formed in 1842 when the Ostra Dam was "
                "completed. The lake supplies drinking water to the town of Kelby, whose "
                "population reached 12,000 in 1910.")
FEWSHOT_EXAMPLES = [  # (question, answer) pairs over the same fictional passage
    ("When was Lake Varnell formed?", "Lake Varnell was formed in 1842."),
    ("When was the Ostra Dam demolished?", UNANSWERABLE),             # never stated
    ("What was the population of Kelby in 1842?", UNANSWERABLE),      # changed date
    ("Which town does Lake Varnell not supply with water?", UNANSWERABLE),  # added negation
]

PROMPT_VARIANTS = ("v1", "v2")

# Abstention phrasings seen from instruction-tuned models, matched at the START of the reply
# so that real answers which merely contain "no" (e.g. "No oxygen.") are not caught.
_UNANS_RE = re.compile(
    r"^\W*("
    r"unanswerable|not answerable|cannot be answered|can't be answered|cannot be determined|"
    r"there (is|are) no (information|mention|details?|data|answer|indication)|"
    r"no (information|mention|answer) (is|was|about|on|of|in|regarding)|"
    r"(the )?(provided |given )?(context|passages?|text|documents?)( provided| given)? "
    r"(does|do|did) ?(not|n[\'\u2019]t) "
    r"(contain|mention|say|state|specify|provide|include|give|indicate)|"
    r"(it is|this is) not (mentioned|stated|specified|provided|given|clear)|"
    r"not (mentioned|stated|specified|provided|given) in|"
    r"i (cannot|can[\'\u2019]t|can not|do not|don[\'\u2019]t) (find|know|determine|answer|see)"
    r")", re.I)
_UNANS_WORD = re.compile(r"\bunanswerable\b", re.I)


def build_messages(question: str, context: str, variant: str = "v2") -> list[dict]:
    if variant == "v1":
        return [{"role": "system", "content": RAG_SYSTEM_PROMPT_V1},
                {"role": "user", "content": RAG_USER_TEMPLATE.format(context=context, question=question)}]
    if variant != "v2":
        raise ValueError(f"unknown prompt variant {variant!r}; choose from {PROMPT_VARIANTS}")
    msgs = [{"role": "system", "content": RAG_SYSTEM_PROMPT_V2}]
    for q, a in FEWSHOT_EXAMPLES:
        msgs += [{"role": "user", "content": RAG_USER_TEMPLATE.format(context=_FEWSHOT_CTX, question=q)},
                 {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": RAG_USER_TEMPLATE.format(context=context, question=question)})
    return msgs


def is_unanswerable(answer: str) -> bool:
    """True if the model abstained. We accept a few paraphrases besides the exact keyword,
    because a model that says "The context does not mention X" did abstain, and counting
    it as an answer would unfairly hurt both the abstention metrics and faithfulness."""
    a = answer.strip()
    return a == "" or bool(_UNANS_RE.match(a)) or bool(_UNANS_WORD.search(a))


def answer_question(llm, question: str, context: str, variant: str = "v2") -> dict:
    raw = llm.chat(build_messages(question, context, variant))
    flag = is_unanswerable(raw)
    return {"raw_answer": raw, "unanswerable_flag": flag,
            "answer": UNANSWERABLE if flag else raw,
            # for SQuAD EM/F1, abstention is the empty string
            "squad_pred": NO_ANSWER if flag else raw}
