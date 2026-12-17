"""Pipeline B: Retrieval-Augmented Generation with an explicit "Unanswerable" contract."""
from __future__ import annotations

import re

from .text_norm import NO_ANSWER

UNANSWERABLE = "Unanswerable"

RAG_SYSTEM_PROMPT = (
    "You are a careful question-answering assistant.\n"
    "Rules:\n"
    "1. Answer ONLY with information stated in the numbered context passages. "
    "Do not use outside knowledge.\n"
    "2. If the passages do not contain the answer, reply with exactly the single word: "
    f"{UNANSWERABLE}\n"
    "3. Be concise: give the answer as a short phrase or one sentence. "
    "Do not repeat the question and do not explain your reasoning."
)

RAG_USER_TEMPLATE = "Context passages:\n{context}\n\nQuestion: {question}\nAnswer:"

_UNANS_RE = re.compile(r"^\W*(unanswerable|not answerable|cannot be answered|"
                       r"the (context|passages?) (does|do) not (contain|mention|say))", re.I)


def build_messages(question: str, context: str) -> list[dict]:
    return [{"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": RAG_USER_TEMPLATE.format(context=context, question=question)}]


def is_unanswerable(answer: str) -> bool:
    """True if the model abstained. We accept a few paraphrases besides the exact keyword,
    because a model that says "The context does not mention X" did abstain, and counting
    it as an answer would unfairly hurt both the abstention metrics and faithfulness."""
    return bool(_UNANS_RE.match(answer.strip())) or answer.strip() == ""


def answer_question(llm, question: str, context: str) -> dict:
    raw = llm.chat(build_messages(question, context))
    flag = is_unanswerable(raw)
    return {"raw_answer": raw, "unanswerable_flag": flag,
            "answer": UNANSWERABLE if flag else raw,
            # for SQuAD EM/F1, abstention is the empty string
            "squad_pred": NO_ANSWER if flag else raw}
