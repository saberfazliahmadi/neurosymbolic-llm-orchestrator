"""Corpus statistics used for index sizing and query planning.

* **Zipf's law** - rank-frequency: ``r * P(r) ~ c``. A good fit justifies aggressive
  stop-word pruning and posting-list compression.
* **Heaps' law** - vocabulary growth ``V(n) = k * n**beta``. Lets us forecast index
  memory when the policy corpus grows (e.g. new carrier contracts every quarter).
* **Co-occurrence estimation** - for a two-term AND query the independence
  assumption predicts ``|A and B| ~ |A| * |B| / N``; comparing against the
  observed count exposes multi-word legal phrases (high lift) that should be
  indexed as bigrams.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from orchestrator.retrieval.tokenizer import BilingualTokenizer, TokenizerConfig


@dataclass(frozen=True)
class ZipfFit:
    """Log-log least-squares fit of frequency against rank."""

    exponent: float
    """Fitted ``s`` in ``P(r) ~ r**-s`` (Zipf predicts ~1)."""
    constant_c: float
    """Mean of ``r * P(r)`` over the fitted ranks (Zipf predicts ~0.1 for English)."""
    r_squared: float
    vocabulary_size: int
    total_tokens: int


@dataclass(frozen=True)
class HeapsFit:
    """Fit of vocabulary size against number of tokens seen."""

    k: float
    beta: float
    r_squared: float
    points: int


@dataclass(frozen=True)
class CooccurrenceEstimate:
    """Independence estimate vs. observed document co-occurrence for a term pair."""

    term_a: str
    term_b: str
    docs_a: int
    docs_b: int
    observed_ab: int
    independence_estimate_ab: float
    lift: float
    pmi: float | None
    """Pointwise mutual information in bits; ``None`` when the pair never co-occurs."""


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return slope, intercept and R^2 of an ordinary least-squares line."""
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    ss_res = float(np.sum((y - predicted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(intercept), r2


class CorpusAnalyzer:
    """Computes Zipf/Heaps statistics and co-occurrence estimates over a corpus."""

    def __init__(self, documents: Sequence[str], tokenizer: BilingualTokenizer | None = None):
        # Statistics are computed on surface word forms (no stemming / stop-word
        # removal) because that is what the laws describe.
        self._tokenizer = tokenizer or BilingualTokenizer(
            TokenizerConfig(remove_stopwords=False, apply_stemming=False, decompound=False)
        )
        self._docs = [self._tokenizer.tokenize(d) for d in documents]
        self._stream = [t for doc in self._docs for t in doc]
        if not self._stream:
            raise ValueError("corpus is empty after tokenisation")
        self._doc_sets = [set(doc) for doc in self._docs]

    @property
    def total_tokens(self) -> int:
        """Number of tokens in the corpus."""
        return len(self._stream)

    def zipf(self, max_rank: int | None = None) -> ZipfFit:
        """Fit Zipf's law; ``max_rank`` trims the noisy hapax tail."""
        counts = Counter(self._stream)
        freqs = np.array(sorted(counts.values(), reverse=True), dtype=np.float64)
        if max_rank is not None:
            freqs = freqs[:max_rank]
        ranks = np.arange(1, len(freqs) + 1, dtype=np.float64)
        if len(freqs) < 2:
            return ZipfFit(
                1.0, float(freqs[0] / self.total_tokens), 1.0, len(counts), self.total_tokens
            )
        slope, _, r2 = _linear_fit(np.log(ranks), np.log(freqs))
        probs = freqs / self.total_tokens
        return ZipfFit(
            exponent=-slope,
            constant_c=float(np.mean(ranks * probs)),
            r_squared=r2,
            vocabulary_size=len(counts),
            total_tokens=self.total_tokens,
        )

    def heaps(self, samples: int = 25) -> HeapsFit:
        """Fit Heaps' law by sampling vocabulary size along the token stream."""
        n_total = len(self._stream)
        checkpoints = sorted({max(2, int(x)) for x in np.geomspace(10, n_total, num=samples)})
        seen: set[str] = set()
        ns: list[float] = []
        vs: list[float] = []
        idx = 0
        for i, token in enumerate(self._stream, start=1):
            seen.add(token)
            if idx < len(checkpoints) and i == checkpoints[idx]:
                ns.append(float(i))
                vs.append(float(len(seen)))
                idx += 1
        if len(ns) < 2:
            return HeapsFit(k=float(len(seen)), beta=1.0, r_squared=1.0, points=len(ns))
        beta, log_k, r2 = _linear_fit(np.log(np.array(ns)), np.log(np.array(vs)))
        return HeapsFit(k=math.exp(log_k), beta=beta, r_squared=r2, points=len(ns))

    def predict_vocabulary(self, n_tokens: int) -> int:
        """Forecast vocabulary size for a larger corpus using the Heaps fit."""
        fit = self.heaps()
        return round(fit.k * math.pow(n_tokens, fit.beta))

    def cooccurrence(self, term_a: str, term_b: str) -> CooccurrenceEstimate:
        """Compare the independence estimate of ``|A AND B|`` with the observed count."""
        a = self._normalise(term_a)
        b = self._normalise(term_b)
        n_docs = len(self._doc_sets)
        docs_a = sum(1 for d in self._doc_sets if a in d)
        docs_b = sum(1 for d in self._doc_sets if b in d)
        observed = sum(1 for d in self._doc_sets if a in d and b in d)
        expected = docs_a * docs_b / n_docs if n_docs else 0.0
        lift = observed / expected if expected > 0 else 0.0
        pmi = math.log2(lift) if lift > 0 else None
        return CooccurrenceEstimate(a, b, docs_a, docs_b, observed, expected, lift, pmi)

    def _normalise(self, term: str) -> str:
        tokens = self._tokenizer.tokenize(term)
        if len(tokens) != 1:
            raise ValueError(f"expected a single term, got {term!r} -> {tokens}")
        return tokens[0]
