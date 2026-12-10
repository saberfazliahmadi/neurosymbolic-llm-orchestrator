"""Hybrid sparse + dense retrieval with weighted Reciprocal Rank Fusion.

Sparse side: BM25 (or TF-IDF cosine) over unigrams and bigrams of the bilingual
tokenizer's output, so decompounded German terms and exact legal phrases both score.

Dense side: a deterministic *concept-hashing* embedder. Tokens that belong to a
bilingual concept (``zoll`` / ``customs``) hash into the same feature, which gives
cheap cross-lingual matching without a model download. Any real embedding model
can be plugged in through :class:`EmbeddingProvider`.

Fusion: weighted RRF, ``score(d) = (1-a)/(k + r_sparse(d)) + a/(k + r_dense(d))``.
RRF only uses ranks, so it is immune to the incomparable score scales of BM25 and
cosine similarity.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import resources
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from orchestrator.retrieval.tokenizer import BilingualTokenizer, fold, stem

FloatArray = npt.NDArray[np.float64]

_CONCEPT_SURFACE: dict[str, tuple[str, ...]] = {
    "customs": ("zoll", "customs", "verzollung"),
    "deadline": ("frist", "deadline", "cutoff"),
    "hazard": ("gefahr", "gefahrgut", "hazard", "hazardous", "dangerous"),
    "credit": ("gutschrift", "credit"),
    "invoice": ("rechnung", "invoice", "billing"),
    "delivery": ("lieferung", "liefer", "zustellung", "anlieferung", "delivery", "deliver"),
    "carrier": ("spediteur", "frachtfuehrer", "fracht", "carrier", "haulier", "forwarder"),
    "data": ("daten", "data"),
    "protection": ("schutz", "protection", "privacy"),
    "liability": ("haftung", "liability"),
    "contract": ("vertrag", "vereinbarung", "contract", "agreement"),
    "temperature": ("temperatur", "temperature"),
    "cold": ("kuehl", "kuehlung", "kuehlware", "cold", "refrigerated", "chilled"),
    "chain": ("kette", "ketten", "chain"),
    "shipment": ("sendung", "versand", "shipment", "consignment"),
    "approval": ("freigabe", "approval", "approve", "approved", "sign-off"),
    "license": ("genehmigung", "lizenz", "license", "licence", "permit"),
    "export": ("ausfuhr", "export"),
    "import": ("einfuhr", "import"),
    "penalty": ("strafe", "vertragsstrafe", "penalty", "malus"),
    "delay": ("verzug", "verspaetung", "delay", "late"),
    "window": ("fenster", "zeitfenster", "window", "slot"),
    "dock": ("rampe", "dock"),
    "warehouse": ("lager", "warehouse", "depot"),
    "log": ("protokoll", "log", "record"),
    "escalation": ("eskalation", "escalation", "escalate"),
    "inspection": ("pruefung", "inspektion", "beschau", "inspection", "check"),
    "policy": ("richtlinie", "directive", "policy", "guideline"),
    "diligence": ("sorgfalt", "sorgfaltspflicht", "diligence"),
    "battery": ("batterie", "akku", "battery", "batteries"),
    "pharma": ("arzneimittel", "pharma", "pharmaceutical", "medicine"),
    "vaccine": ("impfstoff", "impf", "vaccine"),
    "threshold": ("schwelle", "schwellenwert", "grenze", "threshold", "limit"),
    "amount": ("betrag", "wert", "amount", "value"),
    "storage": ("speicherung", "hosting", "storage", "stored", "hosted"),
    "location": ("standort", "ort", "location", "region"),
    "backup": ("ersatz", "backup", "fallback", "replacement"),
    "reroute": ("umleitung", "umleiten", "reroute", "rerouting", "diversion"),
    "exclusion": ("ausschluss", "exclusion"),
    "clause": ("klausel", "clause"),
    "clearance": ("abfertigung", "clearance"),
    "monitoring": ("ueberwachung", "monitoring", "telemetry", "telemetrie"),
    "personal": ("personenbezogen", "personenbezogene", "personal"),
    "insurance": ("versicherung", "insurance"),
    "customer": ("kunde", "kunden", "customer", "consignee"),
    "certificate": ("zertifikat", "zertifizierung", "certificate", "certification", "certified"),
    "sensor": ("sensor", "sensoren", "logger"),
    "dual_use": ("dual", "doppel", "doppelten"),
}


def _build_concept_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for concept, words in _CONCEPT_SURFACE.items():
        for word in words:
            folded = fold(word)
            mapping[folded] = concept
            mapping[stem(folded)] = concept
    return mapping


CONCEPT_MAP: dict[str, str] = _build_concept_map()


def _stable_hash(text: str) -> int:
    """Process-independent 64-bit hash (Python's ``hash`` is salted per process)."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


class EmbeddingProvider(Protocol):
    """Pluggable dense encoder (e.g. a sentence-transformer behind an HTTP endpoint)."""

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""
        ...

    def embed(self, texts: Sequence[str]) -> FloatArray:
        """Return an L2-normalised ``(len(texts), dim)`` matrix."""
        ...


@dataclass
class ConceptHashEmbedder:
    """Deterministic, dependency-free bilingual embedding via signed feature hashing."""

    dim: int = 384
    concept_weight: float = 2.0
    token_weight: float = 1.0
    trigram_weight: float = 0.25
    tokenizer: BilingualTokenizer = field(default_factory=BilingualTokenizer)

    def _add(self, vec: FloatArray, key: str, weight: float) -> None:
        h = _stable_hash(key)
        vec[h % self.dim] += weight if (h >> 63) & 1 else -weight

    def embed_one(self, text: str) -> FloatArray:
        """Embed one text."""
        vec = np.zeros(self.dim, dtype=np.float64)
        for token in self.tokenizer.tokenize(text):
            concept = CONCEPT_MAP.get(token)
            if concept is not None:
                self._add(vec, f"c:{concept}", self.concept_weight)
            else:
                self._add(vec, f"t:{token}", self.token_weight)
            padded = f"#{token}#"
            for i in range(len(padded) - 2):
                self._add(vec, f"g:{padded[i : i + 3]}", self.trigram_weight)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed(self, texts: Sequence[str]) -> FloatArray:
        """Embed a batch."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        return np.vstack([self.embed_one(t) for t in texts])


@dataclass(frozen=True)
class Document:
    """A policy, contract or SLA document."""

    doc_id: str
    title: str
    text: str
    lang: str = "de"


@dataclass(frozen=True)
class RetrievalConfig:
    """Tunable retrieval hyper-parameters (optimised by ``search.local_optimizer``)."""

    rrf_k: float = 60.0
    dense_weight: float = 0.5
    ngram_weight: float = 0.5
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    chunk_size: int = 120
    sparse_model: Literal["bm25", "tfidf"] = "bm25"


TUNED_RETRIEVAL_CONFIG = RetrievalConfig(
    rrf_k=85.0, dense_weight=0.75, ngram_weight=0.0, bm25_k1=0.5, bm25_b=0.54, chunk_size=91
)
"""Simulated-annealing optimum on the bundled validation queries (seed 7, 60 iterations).

Reproduced by ``benchmarks/run_benchmark.py``; evaluated on held-out queries there.
"""


@dataclass(frozen=True)
class SearchHit:
    """Document-level fused result."""

    doc_id: str
    title: str
    score: float
    sparse_rank: int | None
    dense_rank: int | None


@dataclass(frozen=True)
class _Chunk:
    doc_index: int
    text: str


def _terms(tokens: list[str]) -> Counter[str]:
    """Unigrams plus ``a__b`` bigrams."""
    counts: Counter[str] = Counter(tokens)
    counts.update(f"{a}__{b}" for a, b in itertools.pairwise(tokens))
    return counts


class HybridIndex:
    """In-memory hybrid index over chunked documents."""

    def __init__(
        self,
        documents: Sequence[Document],
        config: RetrievalConfig | None = None,
        embedder: EmbeddingProvider | None = None,
        tokenizer: BilingualTokenizer | None = None,
    ) -> None:
        if not documents:
            raise ValueError("HybridIndex requires at least one document")
        self.config = config or RetrievalConfig()
        self.documents = list(documents)
        self.tokenizer = tokenizer or BilingualTokenizer()
        self.embedder: EmbeddingProvider = embedder or ConceptHashEmbedder(tokenizer=self.tokenizer)
        self._chunks = self._chunk_documents()
        chunk_tokens = [self.tokenizer.tokenize(c.text) for c in self._chunks]
        self._tf = [_terms(toks) for toks in chunk_tokens]
        self._lengths = np.array([len(t) for t in chunk_tokens], dtype=np.float64)
        self._avg_len = float(self._lengths.mean()) if len(self._lengths) else 0.0
        self._df: Counter[str] = Counter()
        self._postings: dict[str, list[int]] = defaultdict(list)
        for idx, tf in enumerate(self._tf):
            for term in tf:
                self._df[term] += 1
                self._postings[term].append(idx)
        self._n = len(self._chunks)
        self._tfidf_norms = np.array([self._tfidf_norm(tf) for tf in self._tf])
        self._dense = self.embedder.embed([c.text for c in self._chunks])

    # ------------------------------------------------------------------ building
    def _chunk_documents(self) -> list[_Chunk]:
        size = max(10, self.config.chunk_size)
        stride = max(5, int(size * 0.8))  # 20 % overlap keeps clauses intact at borders
        chunks: list[_Chunk] = []
        for i, doc in enumerate(self.documents):
            words = f"{doc.title}. {doc.text}".split()
            if len(words) <= size:
                chunks.append(_Chunk(i, " ".join(words)))
                continue
            for start in range(0, len(words), stride):
                chunks.append(_Chunk(i, " ".join(words[start : start + size])))
                if start + size >= len(words):
                    break
        return chunks

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def _weight(self, term: str) -> float:
        return self.config.ngram_weight if "__" in term else 1.0

    def _tfidf_norm(self, tf: Counter[str]) -> float:
        return math.sqrt(sum((self._weight(t) * c * self._idf(t)) ** 2 for t, c in tf.items()))

    # ------------------------------------------------------------------ scoring
    def sparse_scores(self, query: str) -> FloatArray:
        """Per-chunk sparse score (BM25 or TF-IDF cosine)."""
        q_tf = _terms(self.tokenizer.tokenize(query))
        scores = np.zeros(self._n, dtype=np.float64)
        cfg = self.config
        if cfg.sparse_model == "bm25":
            for term, q_count in q_tf.items():
                idf = self._idf(term)
                w = self._weight(term)
                for idx in self._postings.get(term, ()):
                    f = self._tf[idx][term]
                    denom = f + cfg.bm25_k1 * (
                        1 - cfg.bm25_b + cfg.bm25_b * self._lengths[idx] / (self._avg_len or 1.0)
                    )
                    scores[idx] += w * q_count * idf * f * (cfg.bm25_k1 + 1) / denom
            return scores
        q_norm = self._tfidf_norm(q_tf)
        if q_norm == 0:
            return scores
        for term, q_count in q_tf.items():
            w = self._weight(term) * self._idf(term)
            for idx in self._postings.get(term, ()):
                scores[idx] += (w * q_count) * (w * self._tf[idx][term])
        norms = self._tfidf_norms * q_norm
        return np.divide(scores, norms, out=np.zeros_like(scores), where=norms > 0)

    def dense_scores(self, query: str) -> FloatArray:
        """Per-chunk cosine similarity."""
        q = self.embedder.embed([query])[0]
        return np.asarray(self._dense @ q, dtype=np.float64)

    def _doc_level(self, chunk_scores: FloatArray) -> FloatArray:
        doc_scores = np.full(len(self.documents), -np.inf)
        for chunk, score in zip(self._chunks, chunk_scores, strict=True):
            doc_scores[chunk.doc_index] = max(doc_scores[chunk.doc_index], score)
        return doc_scores

    @staticmethod
    def _ranks(scores: FloatArray, positive_only: bool) -> dict[int, int]:
        order = np.argsort(-scores, kind="stable")
        ranks: dict[int, int] = {}
        for rank, idx in enumerate(order, start=1):
            if positive_only and scores[idx] <= 0:
                break
            ranks[int(idx)] = rank
        return ranks

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Return the ``top_k`` documents by weighted reciprocal rank fusion."""
        sparse_rank = self._ranks(self._doc_level(self.sparse_scores(query)), positive_only=True)
        dense_rank = self._ranks(self._doc_level(self.dense_scores(query)), positive_only=True)
        k = self.config.rrf_k
        alpha = self.config.dense_weight
        fused: dict[int, float] = defaultdict(float)
        for idx, rank in sparse_rank.items():
            fused[idx] += (1.0 - alpha) / (k + rank)
        for idx, rank in dense_rank.items():
            fused[idx] += alpha / (k + rank)
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [
            SearchHit(
                doc_id=self.documents[i].doc_id,
                title=self.documents[i].title,
                score=score,
                sparse_rank=sparse_rank.get(i),
                dense_rank=dense_rank.get(i),
            )
            for i, score in ordered
        ]


@dataclass(frozen=True)
class ValidationQuery:
    """Query with graded relevant documents for offline evaluation."""

    query: str
    relevant: tuple[str, ...]


def load_policy_corpus() -> tuple[list[Document], list[ValidationQuery]]:
    """Load the bundled bilingual DACH policy corpus and its validation queries."""
    raw = json.loads(
        resources.files("orchestrator.data").joinpath("policy_corpus.json").read_text("utf-8")
    )
    docs = [Document(**d) for d in raw["documents"]]
    queries = [ValidationQuery(q["query"], tuple(q["relevant"])) for q in raw["validation"]]
    return docs, queries


def mean_reciprocal_rank(
    index: HybridIndex, queries: Sequence[ValidationQuery], k: int = 10
) -> float:
    """MRR@k of ``index`` over ``queries``."""
    if not queries:
        return 0.0
    total = 0.0
    for q in queries:
        for rank, hit in enumerate(index.search(q.query, top_k=k), start=1):
            if hit.doc_id in q.relevant:
                total += 1.0 / rank
                break
    return total / len(queries)
