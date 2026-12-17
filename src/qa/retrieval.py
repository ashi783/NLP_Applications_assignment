"""Dense retriever for Pipeline B (the "R" in RAG).

Knowledge base = every unique paragraph of the SQuAD v2 validation split (~1.2k passages
from 35 Wikipedia articles). Passages and questions are embedded with a sentence-transformer
and ranked by cosine similarity. At this size, exact search with a NumPy dot product is
instant, so a vector database (FAISS / Chroma) would add a dependency and no benefit.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


class DenseRetriever:
    def __init__(self, passages: Sequence[str], titles: Sequence[str] | None = None,
                 model_id: str = "sentence-transformers/all-MiniLM-L6-v2", device=None,
                 batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.passages = list(passages)
        self.titles = list(titles) if titles is not None else [""] * len(self.passages)
        self.encoder = SentenceTransformer(model_id, device=device)
        self.emb = self.encode(self.passages, batch_size=batch_size)

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return self.encoder.encode(list(texts), batch_size=batch_size, convert_to_numpy=True,
                                   normalize_embeddings=True, show_progress_bar=False)

    def search(self, queries: Sequence[str], k: int = 3) -> list[list[tuple[int, float]]]:
        """Top-k (passage_index, cosine_score) per query, best first."""
        q = self.encode(queries)
        sims = q @ self.emb.T
        top = np.argsort(-sims, axis=1)[:, :k]
        return [[(int(j), float(sims[i, j])) for j in row] for i, row in enumerate(top)]


def format_context(passages: Sequence[str], titles: Sequence[str] | None = None) -> str:
    """Numbered passages, as they are shown to the LLM."""
    titles = titles or [""] * len(passages)
    return "\n\n".join(f"[{i + 1}] ({t.replace('_', ' ')}) {p}" if t else f"[{i + 1}] {p}"
                       for i, (p, t) in enumerate(zip(passages, titles)))
