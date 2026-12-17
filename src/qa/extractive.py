"""Pipeline A: extractive QA with an encoder (RoBERTa fine-tuned on SQuAD 2.0).

For every question we return a ranked Top-K list of candidate spans with confidence
scores. The "no answer" option competes in the same ranking: the model's null score
(start = end = <s>, the first token) becomes the candidate NO_ANSWER (""), so the system can
flag "unanswerable" at rank 1 and still offer spans below it, or vice versa.

Span scoring (implemented here directly, so it works on transformers v4 and v5. v5 removed
the "question-answering" pipeline):
  * long paragraphs are split into overlapping windows (max_length=384, stride=128)
  * in each window, softmax over start logits and over end logits (context tokens + <s>)
  * score(span) = P(start) * P(end), for end >= start and length <= max_answer_len tokens
  * score(no answer) = P(start=<s>) * P(end=<s>), minimum over windows (the window that sees
    the most evidence of an answer decides)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .text_norm import NO_ANSWER, normalize_answer

NO_ANSWER_LABEL = "[NO_ANSWER]"


class ExtractiveQA:
    def __init__(self, model_id: str = "deepset/roberta-base-squad2", device: str | None = None,
                 max_length: int = 384, stride: int = 128):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_id).to(self.device).eval()
        self.max_length, self.stride = max_length, stride
        self.model_id = model_id

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _score_batch(self, questions, contexts, k, max_answer_len, n_best):
        import torch

        enc = self.tok(list(questions), list(contexts), truncation="only_second",
                       max_length=self.max_length, stride=self.stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True,
                       padding="longest", return_tensors="pt")
        sample_map = enc.pop("overflow_to_sample_mapping").tolist()
        offsets = enc.pop("offset_mapping").tolist()
        inputs = {k_: v.to(self.device) for k_, v in enc.items() if k_ in ("input_ids", "attention_mask")}
        with torch.no_grad():
            out = self.model(**inputs)
        start_all = out.start_logits.float().cpu().numpy()
        end_all = out.end_logits.float().cpu().numpy()

        cands = [[] for _ in questions]
        null = [1.0] * len(questions)
        for f, ex_i in enumerate(sample_map):
            seq_ids = enc.sequence_ids(f)
            ctx_mask = np.array([s == 1 for s in seq_ids])
            allowed = ctx_mask.copy()
            allowed[0] = True  # <s> token = "no answer"
            s_log = np.where(allowed, start_all[f], -1e9)
            e_log = np.where(allowed, end_all[f], -1e9)
            p_s = np.exp(s_log - s_log.max()); p_s /= p_s.sum()
            p_e = np.exp(e_log - e_log.max()); p_e /= p_e.sum()
            null[ex_i] = min(null[ex_i], float(p_s[0] * p_e[0]))

            ctx_idx = np.where(ctx_mask)[0]
            top_s = ctx_idx[np.argsort(-p_s[ctx_idx])[:n_best]]
            top_e = ctx_idx[np.argsort(-p_e[ctx_idx])[:n_best]]
            for s in top_s:
                for e in top_e:
                    if e < s or e - s + 1 > max_answer_len:
                        continue
                    c0, c1 = offsets[f][s][0], offsets[f][e][1]
                    cands[ex_i].append({"answer": contexts[ex_i][c0:c1], "score": float(p_s[s] * p_e[e]),
                                        "start": c0, "end": c1})
        for i in range(len(questions)):
            cands[i].append({"answer": NO_ANSWER, "score": null[i], "start": 0, "end": 0})
        return [dedupe_candidates(c, k) for c in cands]

    def predict_topk(self, questions: Sequence[str], contexts: Sequence[str], k: int = 10,
                     batch_size: int = 16, max_answer_len: int = 30, n_best: int = 20,
                     progress: bool = True) -> list[list[dict]]:
        """Top-k ranked candidates per question: [{rank, answer, score, start, end}, ...]."""
        out = []
        for b in range(0, len(questions), batch_size):
            out += self._score_batch(questions[b:b + batch_size], contexts[b:b + batch_size],
                                     k, max_answer_len, n_best)
            if progress and (b // batch_size) % 10 == 0:
                print(f"  {min(b + batch_size, len(questions))}/{len(questions)} questions")
        return out


def dedupe_candidates(cands: list[dict], k: int) -> list[dict]:
    """Merge candidates whose normalised text is identical (the same span is often found in
    two overlapping windows, or with/without a leading "the"); keep the highest score, re-rank."""
    best: dict[str, dict] = {}
    for c in cands:
        text = c["answer"].strip()
        key = normalize_answer(text) if text else NO_ANSWER
        if text and not key:  # span made only of punctuation/articles: not a real answer
            continue
        if key not in best or c["score"] > best[key]["score"]:
            best[key] = c
    ranked = sorted(best.values(), key=lambda c: c["score"], reverse=True)[:k]
    return [{"rank": i + 1, "answer": c["answer"].strip(), "score": float(c["score"]),
             "start": int(c.get("start", 0)), "end": int(c.get("end", 0))}
            for i, c in enumerate(ranked)]


def candidates_to_frame(df: pd.DataFrame, all_cands: list[list[dict]]) -> pd.DataFrame:
    """Long table: one row per (question, candidate), for saving and display."""
    rows = []
    for (_, ex), cands in zip(df.iterrows(), all_cands):
        for c in cands:
            rows.append({"id": ex["id"], "question": ex["question"],
                         "is_impossible": ex["is_impossible"], "rank": c["rank"],
                         "answer": c["answer"] or NO_ANSWER_LABEL, "score": round(c["score"], 4)})
    return pd.DataFrame(rows)


def top1_prediction(cands: list[dict]) -> str:
    """Top-ranked candidate; "" means the system flags the question as unanswerable."""
    return cands[0]["answer"] if cands else NO_ANSWER
