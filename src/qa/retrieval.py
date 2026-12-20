"""Dense retriever for Pipeline B (the "R" in RAG).

Knowledge base = every unique paragraph of the SQuAD v2 validation split (~1.2k passages
from 35 Wikipedia articles). Passages and questions are embedded with a sentence-transformer
and ranked by cosine similarity. At this size, exact search with a NumPy dot product is
instant, so a vector database (FAISS / Chroma) would add a dependency and no benefit.

all-MiniLM-L6-v2 reads at most 256 word-pieces, and about 9% of SQuAD paragraphs are longer,
so their tails would be silently ignored. Long passages are therefore split into
overlapping word windows that each fit the encoder; a passage scores as its best chunk
(max-pooling), and the LLM still receives the whole passage.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


class DenseRetriever:
    def __init__(self, passages: Sequence[str], titles: Sequence[str] | None = None,
                 model_id: str = "sentence-transformers/all-MiniLM-L6-v2", device=None,
                 batch_size: int = 64, chunk: bool = True, chunk_overlap: int = 64):
        from sentence_transformers import SentenceTransformer

        self.passages = list(passages)
        self.titles = list(titles) if titles is not None else [""] * len(self.passages)
        self.encoder = SentenceTransformer(model_id, device=device)
        self.max_tokens = int(self.encoder.max_seq_length)
        self.window = self.max_tokens - 2          # room for [CLS] and [SEP]
        self.chunk_overlap = min(chunk_overlap, self.window // 2)
        self.chunks, owner = [], []
        for i, p in enumerate(self.passages):
            pieces = self._split(p) if chunk else [p]
            self.chunks += pieces
            owner += [i] * len(pieces)
        self.chunk_owner = np.asarray(owner)
        self.n_passages_split = int(np.sum(np.bincount(self.chunk_owner) > 1))
        self.emb = self.encode(self.chunks, batch_size=batch_size)

    def _split(self, passage: str) -> list[str]:
        """The passage itself if it fits the encoder, else overlapping windows of
        `self.window` word-pieces, cut at word-piece boundaries of the original text."""
        enc = self.encoder.tokenizer(passage, add_special_tokens=False, return_offsets_mapping=True,
                                     verbose=False)
        offsets = enc["offset_mapping"]
        if len(offsets) <= self.window:
            return [passage]
        step, out = self.window - self.chunk_overlap, []
        for start in range(0, len(offsets), step):
            end = min(start + self.window, len(offsets))
            out.append(passage[offsets[start][0]:offsets[end - 1][1]])
            if end == len(offsets):
                break
        return out

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return self.encoder.encode(list(texts), batch_size=batch_size, convert_to_numpy=True,
                                   normalize_embeddings=True, show_progress_bar=False)

    def search(self, queries: Sequence[str], k: int = 3) -> list[list[tuple[int, float]]]:
        """Top-k (passage_index, cosine_score) per query, best first. A passage's score is
        the best score of any of its chunks."""
        q = self.encode(queries)
        chunk_sims = q @ self.emb.T
        sims = np.full((len(queries), len(self.passages)), -np.inf, dtype=chunk_sims.dtype)
        np.maximum.at(sims, (slice(None), self.chunk_owner), chunk_sims)
        top = np.argsort(-sims, axis=1)[:, :k]
        return [[(int(j), float(sims[i, j])) for j in row] for i, row in enumerate(top)]


def format_context(passages: Sequence[str], titles: Sequence[str] | None = None) -> str:
    """Numbered passages, as they are shown to the LLM."""
    titles = titles or [""] * len(passages)
    return "\n\n".join(f"[{i + 1}] ({t.replace('_', ' ')}) {p}" if t else f"[{i + 1}] {p}"
                       for i, (p, t) in enumerate(zip(passages, titles)))
