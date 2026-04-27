"""Deterministic text vectorization, cosine similarity, and BM25 lexical scoring."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text into normalized lowercase alphanumeric tokens."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]
    return tokens


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "big")
    index = raw % dim
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return index, sign


def embed_text(text: str, dim: int = 192) -> list[float]:
    """Compute a deterministic L2-normalized hybrid token + char-trigram embedding."""
    vec = [0.0] * dim
    tokens = tokenize(text, remove_stopwords=False)
    for tok in tokens:
        idx, sign = _hash_bucket(f"w:{tok}", dim)
        weight = 1.0 if tok in _STOPWORDS else 2.2
        vec[idx] += sign * weight
        padded = f"<{tok}>"
        for i in range(len(padded) - 2):
            tri = padded[i : i + 3]
            t_idx, t_sign = _hash_bucket(f"c:{tri}", dim)
            vec[t_idx] += t_sign * 0.65

    for i in range(len(tokens) - 1):
        bg_idx, bg_sign = _hash_bucket(f"bg:{tokens[i]}_{tokens[i + 1]}", dim)
        vec[bg_idx] += bg_sign * 1.5

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


class BM25Index:
    """Lightweight Okapi BM25 lexical index for hybrid retrieval."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_ids: list[str] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    def add_documents(self, items: list[tuple[str, str]]) -> None:
        """Index `(doc_id, text)` pairs."""
        for doc_id, text in items:
            tokens = tokenize(text)
            tf = Counter(tokens)
            self._doc_ids.append(doc_id)
            self._doc_tf.append(tf)
            self._doc_len.append(len(tokens))
            for term in tf:
                self._df[term] += 1
        total_len = sum(self._doc_len)
        self._avgdl = total_len / len(self._doc_len) if self._doc_len else 0.0

    def score(self, query: str) -> list[tuple[str, float]]:
        """Return `(doc_id, bm25_score)` sorted descending."""
        if not self._doc_ids:
            return []
        q_tokens = tokenize(query)
        n_docs = len(self._doc_ids)
        scores: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self._doc_ids):
            tf = self._doc_tf[idx]
            dl = self._doc_len[idx] or 1
            avgdl = self._avgdl or 1.0
            s = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                s += idf * ((freq * (self.k1 + 1.0)) / denom)
            if s > 0.0:
                scores.append((doc_id, s))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores
