"""Retrieval over menu chunks: BM25 (lexical), MiniLM (dense), or a hybrid of both; plus retrieval evaluation.

    idx = MenuIndex(chunks, embedder="hybrid", alpha=0.5); idx.search("two lrg horchata", top_k=3)

Dense embeddings: sentence-transformers/all-MiniLM-L6-v2 through plain `transformers` (mean pooling + L2 norm),
on CPU; loaded once per process. Hybrid = alpha * dense + (1 - alpha) * bm25, each min-max normalised per query.
"""
from __future__ import annotations

import math
import random
import re
import time
from collections import Counter

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
_DENSE: dict = {}
# Order filler: without this, "can i get a lrg orchata" (both menu words misheard) matched only "a"/"i", and the
# hybrid's min-max normalisation blew that noise up to full weight, ranking Harbor Burrito above Horchata.
STOP = {"a", "an", "the", "and", "or", "i", "can", "could", "get", "have", "me", "my", "please", "some", "with",
        "of", "to", "for", "on", "in", "it", "like", "would", "you", "your", "uh", "um", "id", "ill", "want"}


def tokens(s: str) -> list[str]:
    return [t for t in TOKEN.findall(s.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.toks = [tokens(d) for d in docs]
        self.len = np.array([len(t) for t in self.toks], float)
        self.avg = float(self.len.mean()) if len(self.len) else 1.0
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def scores(self, q: str) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for w in tokens(q):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(w, 0)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


def dense_encoder(model_id: str = "sentence-transformers/all-MiniLM-L6-v2"):
    if model_id not in _DENSE:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id)
        m = AutoModel.from_pretrained(model_id).eval()

        def encode(texts: list[str]) -> np.ndarray:
            vecs = []
            for i in range(0, len(texts), 64):
                b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
                with torch.no_grad():
                    h = m(**b).last_hidden_state
                mask = b["attention_mask"].unsqueeze(-1).float()
                v = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                vecs.append(torch.nn.functional.normalize(v, dim=-1).numpy())
            return np.concatenate(vecs) if vecs else np.zeros((0, 384), np.float32)
        _DENSE[model_id] = encode
    return _DENSE[model_id]


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0 or x.max() - x.min() < 1e-12:
        return np.zeros_like(x) if x.size and x.max() <= 0 else np.ones_like(x) * (x.size > 0)
    return (x - x.min()) / (x.max() - x.min())


class MenuIndex:
    def __init__(self, chunks: list[dict], embedder: str = "hybrid", alpha: float = 0.5):
        t0 = time.perf_counter()
        self.chunks, self.embedder, self.alpha = chunks, embedder, float(alpha)
        texts = [c["text"] for c in chunks]
        self.bm25 = BM25(texts) if embedder in ("bm25", "hybrid") else None
        self.vecs = dense_encoder()(texts) if embedder in ("minilm", "hybrid") and texts else None
        self.build_ms = (time.perf_counter() - t0) * 1000

    def search(self, query: str, top_k: int = 3, min_score: float = 0.0) -> list[dict]:
        if not self.chunks:
            return []
        lex = self.bm25.scores(query) if self.bm25 is not None else None
        den = (self.vecs @ dense_encoder()([query])[0]) if self.vecs is not None else None
        if self.embedder == "bm25":
            score = lex
        elif self.embedder == "minilm":
            score = den
        else:
            score = self.alpha * _minmax(den) + (1 - self.alpha) * _minmax(lex)
        order = np.argsort(-score)[: max(1, int(top_k))]
        hits = []
        for i in order:
            if score[i] < min_score:
                continue
            hits.append({"rank": len(hits) + 1, "chunk_id": int(i), "score": round(float(score[i]), 4),
                         "bm25": None if lex is None else round(float(lex[i]), 3),
                         "dense": None if den is None else round(float(den[i]), 3),
                         "text": self.chunks[i]["text"], "doc": self.chunks[i].get("doc")})
        return hits


def eval_queries(item_names: list[str], seed: int = 7) -> list[tuple[str, str, str]]:
    """(query, kind, item_name): exact name, an ASR-style misspelling, and a partial reference."""
    rng, out = random.Random(seed), []
    for name in item_names:
        n = name.lower()
        out.append((n, "exact", name))
        words = n.split()
        w = max(words, key=len)
        if len(w) > 4:
            k = rng.randrange(1, len(w) - 1)
            typo = w[:k] + w[k + 1:]                            # one dropped letter, like an ASR slip
            out.append((n.replace(w, typo, 1), "misheard", name))
        if len(words) > 1:
            out.append((f"can i get the {words[-1]}", "partial", name))
    return out


def evaluate(index: MenuIndex, item_names: list[str], top_k: int = 5, min_score: float = 0.0) -> dict:
    """Recall@1/3/5 and MRR@k: a hit is a retrieved chunk that contains the item's name."""
    qs = eval_queries(item_names)
    if not qs or not index.chunks:
        return {"queries": 0}
    ranks, by_kind, t0 = [], {}, time.perf_counter()
    for q, kind, name in qs:
        hits = index.search(q, top_k=max(5, top_k), min_score=min_score)
        r = next((h["rank"] for h in hits if name.lower() in h["text"].lower()), None)
        ranks.append(r)
        by_kind.setdefault(kind, []).append(r)
    ms = (time.perf_counter() - t0) * 1000 / len(qs)

    def rec(rs, k):
        return round(sum(1 for r in rs if r is not None and r <= k) / len(rs), 3)

    def mrr(rs):
        return round(sum(1 / r for r in rs if r is not None and r <= top_k) / len(rs), 3)

    return {"queries": len(qs), "recall@1": rec(ranks, 1), "recall@3": rec(ranks, 3), "recall@5": rec(ranks, 5),
            f"mrr@{top_k}": mrr(ranks), "query_ms": round(ms, 2),
            "by_kind": {k: {"n": len(v), "recall@1": rec(v, 1), "recall@3": rec(v, 3)} for k, v in by_kind.items()}}
