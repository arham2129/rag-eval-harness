"""Core RAG evaluation harness: chunking, retrievers, retrieval metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------- chunking
@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str


def chunk_document(doc_id: str, text: str, chunk_size: int = 120,
                   overlap: int = 30) -> list[Chunk]:
    """Sliding word-window chunking with overlap.

    Overlap prevents an answer sentence from being split across a chunk
    boundary and lost to retrieval.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("Expected 0 <= overlap < chunk_size")
    words = text.split()
    chunks, start, cid = [], 0, 0
    step = chunk_size - overlap
    while start < len(words):
        piece = " ".join(words[start:start + chunk_size])
        chunks.append(Chunk(doc_id, cid, piece))
        if start + chunk_size >= len(words):
            break
        cid += 1
        start += step
    return chunks


def load_corpus(corpus_dir: str, chunk_size: int = 120,
                overlap: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.txt")):
        chunks.extend(chunk_document(path.name, path.read_text(),
                                     chunk_size, overlap))
    return chunks


# ---------------------------------------------------------------- retrievers
class TfidfRetriever:
    """Lexical baseline. Zero heavy dependencies, runs anywhere."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english",
                                          ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(c.text for c in chunks)

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix)[0]
        order = np.argsort(sims)[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in order]


class EmbeddingRetriever:
    """Dense retriever via sentence-transformers. Optional dependency —
    install with: pip install sentence-transformers
    """

    name = "embedding"

    def __init__(self, chunks: list[Chunk],
                 model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode([c.text for c in chunks],
                                        normalize_embeddings=True)

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        qv = self.model.encode([query], normalize_embeddings=True)
        sims = (qv @ self.matrix.T)[0]
        order = np.argsort(sims)[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in order]


# ---------------------------------------------------------------- metrics
@dataclass
class EvalResult:
    hit_at: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    per_question: list[dict] = field(default_factory=list)


def evaluate_retriever(retriever, eval_set: list[dict],
                       ks: tuple[int, ...] = (1, 3, 5)) -> EvalResult:
    """Doc-level retrieval metrics.

    Hit@k: fraction of questions whose gold document appears in the top-k
           retrieved chunks (by source doc).
    MRR:   mean reciprocal rank of the first chunk from the gold document.
    """
    max_k = max(ks)
    result = EvalResult(hit_at={k: 0.0 for k in ks})
    reciprocal_ranks = []
    for item in eval_set:
        retrieved = retriever.retrieve(item["question"], k=max_k)
        doc_ranking = [c.doc_id for c, _ in retrieved]
        try:
            rank = doc_ranking.index(item["gold_doc"]) + 1
        except ValueError:
            rank = None
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        for k in ks:
            if rank is not None and rank <= k:
                result.hit_at[k] += 1
        result.per_question.append({
            "question": item["question"], "gold": item["gold_doc"],
            "rank_of_gold": rank, "top1": doc_ranking[0],
        })
    n = len(eval_set)
    result.hit_at = {k: v / n for k, v in result.hit_at.items()}
    result.mrr = float(np.mean(reciprocal_ranks))
    return result
