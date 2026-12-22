"""Retrieval modes (ablation ke liye): dense | bm25 | hybrid | dense_rerank | hybrid_rerank

Har retriever: fn(project, query, k) -> list[{"id","text","meta","score"}]
"""
from __future__ import annotations

import re
from functools import lru_cache

from . import store
from .config import RERANK_MODEL, RERANK_POOL, RRF_K

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# ------------------------------------------------------------------ BM25
@lru_cache(maxsize=8)
def _bm25_index(project: str):
    from rank_bm25 import BM25Okapi

    data = store._collection(project).get(include=["documents", "metadatas"])
    docs = data["documents"]
    return BM25Okapi([tokenize(d) for d in docs]), data["ids"], docs, data["metadatas"]


def bm25(project: str, query: str, k: int) -> list[dict]:
    index, ids, docs, metas = _bm25_index(project)
    scores = index.get_scores(tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [{"id": ids[i], "text": docs[i], "meta": metas[i], "score": float(scores[i])} for i in top]


# ------------------------------------------------------------------- RRF
def rrf(rankings: list[list[dict]], k: int = RRF_K) -> list[dict]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank)."""
    fused: dict[str, float] = {}
    items: dict[str, dict] = {}
    for ranking in rankings:
        for rank, h in enumerate(ranking, 1):
            fused[h["id"]] = fused.get(h["id"], 0.0) + 1.0 / (k + rank)
            items[h["id"]] = h
    order = sorted(fused, key=fused.get, reverse=True)
    return [{**items[i], "score": fused[i]} for i in order]


# -------------------------------------------------------------- reranker
@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)


def rerank(query: str, hits: list[dict], k: int) -> list[dict]:
    if not hits:
        return []
    scores = _reranker().predict([(query, h["text"]) for h in hits])
    ranked = sorted(zip(hits, scores), key=lambda x: -float(x[1]))[:k]
    return [{**h, "score": float(s)} for h, s in ranked]


# ------------------------------------------------------------- retrievers
def dense(project: str, query: str, k: int) -> list[dict]:
    return store.search(project, query, k)


def hybrid(project: str, query: str, k: int) -> list[dict]:
    pool = max(RERANK_POOL, k)
    return rrf([store.search(project, query, pool), bm25(project, query, pool)])[:k]


def dense_rerank(project: str, query: str, k: int) -> list[dict]:
    return rerank(query, store.search(project, query, max(RERANK_POOL, k)), k)


def hybrid_rerank(project: str, query: str, k: int) -> list[dict]:
    return rerank(query, hybrid(project, query, max(RERANK_POOL, k)), k)


RETRIEVERS = {
    "dense": dense,
    "bm25": bm25,
    "hybrid": hybrid,
    "dense_rerank": dense_rerank,
    "hybrid_rerank": hybrid_rerank,
}
