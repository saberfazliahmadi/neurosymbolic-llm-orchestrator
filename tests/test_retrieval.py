"""Tokenizer, corpus statistics and hybrid retrieval."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest

from orchestrator.retrieval.corpus_stats import CorpusAnalyzer
from orchestrator.retrieval.hybrid_index import (
    CONCEPT_MAP,
    TUNED_RETRIEVAL_CONFIG,
    ConceptHashEmbedder,
    Document,
    FloatArray,
    HybridIndex,
    RetrievalConfig,
    ValidationQuery,
    load_policy_corpus,
    mean_reciprocal_rank,
)
from orchestrator.retrieval.tokenizer import (
    BilingualTokenizer,
    TokenizerConfig,
    decompound,
    fold,
    stem,
)


@pytest.mark.parametrize(
    ("compound", "parts"),
    [
        ("Kühlkettenüberwachungsvertrag", {"kuehl", "ueberwachung", "vertrag"}),
        ("Zollabfertigungsfrist", {"zoll", "abfertigung", "frist"}),
        ("Lieferkettenrichtlinie", {"richtlinie"}),
        ("Haftungsausschlussklausel", {"haftung", "ausschluss", "klausel"}),
    ],
)
def test_decompound_splits_logistics_compounds(compound: str, parts: set[str]) -> None:
    assert parts <= set(decompound(fold(compound)))


def test_decompound_rejects_unknown_and_short_words() -> None:
    assert decompound("xyzzyplugh") == ()
    assert decompound("zoll") == ()


def test_tokenize_keeps_full_compound_and_parts() -> None:
    tokens = BilingualTokenizer().tokenize("Zollabfertigungsfrist")
    assert tokens[0] == stem("zollabfertigungsfrist")
    assert {"zoll", "frist"} <= set(tokens)


def test_umlaut_folding_makes_spellings_equivalent() -> None:
    tok = BilingualTokenizer()
    assert tok.tokenize("Kühlkette") == tok.tokenize("Kuehlkette")
    assert fold("Straße") == "strasse"


def test_abbreviations_numbers_hyphens_and_apostrophes() -> None:
    raw = BilingualTokenizer().raw_tokens(
        "Gem. Vertrag z.B. 10.000 EUR, 2,5 °C; carrier's Kühl-Logistik"
    )
    assert "z.b." in raw
    assert "gem." in raw
    assert "10.000" in raw
    assert "2,5" in raw
    assert "carrier" in raw
    assert {"kuehl", "logistik", "kuehllogistik"} <= set(raw)


def test_unknown_abbreviation_like_token_is_split() -> None:
    assert BilingualTokenizer().raw_tokens("frist.") == ["frist"]


def test_stemming_never_mangles_short_codes() -> None:
    assert stem("adr") == "adr"
    assert stem("un3480") == "un3480"
    assert stem("lieferungen") == "liefer"


def test_tokenizer_config_switches() -> None:
    plain = BilingualTokenizer(
        TokenizerConfig(remove_stopwords=False, apply_stemming=False, decompound=False)
    )
    assert plain.tokenize("die Zollabfertigungsfrist") == ["die", "zollabfertigungsfrist"]
    parts_only = BilingualTokenizer(TokenizerConfig(keep_compound=False, apply_stemming=False))
    assert parts_only.tokenize("Zollabfertigungsfrist") == ["zoll", "abfertigung", "frist"]


def test_compound_density() -> None:
    tok = BilingualTokenizer()
    assert tok.compound_density("") == 0.0
    assert tok.compound_density("Zollabfertigungsfrist Vertrag") == pytest.approx(0.5)


# --------------------------------------------------------------------------- corpus stats


def _zipfian_corpus(vocab: int = 300, tokens: int = 20_000) -> list[str]:
    rng = np.random.default_rng(0)
    weights = 1.0 / np.arange(1, vocab + 1)
    words = rng.choice([f"w{i}" for i in range(vocab)], size=tokens, p=weights / weights.sum())
    return [" ".join(words[i : i + 200]) for i in range(0, tokens, 200)]


def test_zipf_fit_recovers_exponent_near_one() -> None:
    fit = CorpusAnalyzer(_zipfian_corpus()).zipf(max_rank=100)
    assert 0.8 < fit.exponent < 1.2
    assert fit.r_squared > 0.9
    assert fit.constant_c > 0


def test_heaps_fit_is_sublinear_and_predictive() -> None:
    analyzer = CorpusAnalyzer(_zipfian_corpus())
    fit = analyzer.heaps()
    assert 0.0 < fit.beta < 1.0
    assert analyzer.predict_vocabulary(40_000) > analyzer.predict_vocabulary(10_000)


def test_cooccurrence_lift_and_independence_estimate() -> None:
    docs = ["kuehl kette alpha", "kuehl kette beta", "zoll frist", "zoll gamma"]
    est = CorpusAnalyzer(docs).cooccurrence("kuehl", "kette")
    assert est.observed_ab == 2
    assert est.independence_estimate_ab == pytest.approx(2 * 2 / 4)
    assert est.lift == pytest.approx(2.0)
    assert est.pmi == pytest.approx(1.0)
    assert CorpusAnalyzer(docs).cooccurrence("kuehl", "zoll").pmi is None


def test_corpus_analyzer_validation() -> None:
    with pytest.raises(ValueError, match="empty"):
        CorpusAnalyzer(["", "   "])
    with pytest.raises(ValueError, match="single term"):
        CorpusAnalyzer(["a b"]).cooccurrence("a b", "a")


def test_policy_corpus_statistics_are_plausible() -> None:
    docs, _ = load_policy_corpus()
    analyzer = CorpusAnalyzer([d.text for d in docs])
    assert analyzer.total_tokens > 1000
    assert 0.3 < analyzer.heaps().beta < 1.0


# --------------------------------------------------------------------------- hybrid index


@pytest.fixture(scope="module")
def policy_index() -> HybridIndex:
    docs, _ = load_policy_corpus()
    return HybridIndex(docs, TUNED_RETRIEVAL_CONFIG)


def test_compound_query_hits_split_policy(policy_index: HybridIndex) -> None:
    assert (
        policy_index.search("Welche Zollfrist gilt bei Exporten in die Schweiz?", 1)[0].doc_id
        == "P03"
    )


def test_cross_lingual_dense_match(policy_index: HybridIndex) -> None:
    hits = policy_index.search("Ersetzt Echtzeit-Telemetrie das manuelle Kühlprotokoll?", 3)
    assert hits[0].doc_id == "P02"
    assert hits[0].dense_rank == 1


def test_validation_mrr_of_tuned_config_beats_naive() -> None:
    docs, queries = load_policy_corpus()
    naive = HybridIndex(
        docs,
        RetrievalConfig(dense_weight=0.0),
        tokenizer=BilingualTokenizer(TokenizerConfig(decompound=False, apply_stemming=False)),
    )
    assert mean_reciprocal_rank(
        HybridIndex(docs, TUNED_RETRIEVAL_CONFIG), queries
    ) > mean_reciprocal_rank(naive, queries)
    assert mean_reciprocal_rank(naive, []) == 0.0


def test_rrf_fusion_formula() -> None:
    docs = [Document("a", "Zoll", "zoll frist"), Document("b", "Haftung", "haftung klausel")]
    idx = HybridIndex(docs, RetrievalConfig(rrf_k=10, dense_weight=0.25))
    hit = idx.search("zoll", 1)[0]
    assert hit.doc_id == "a"
    expected = 0.75 / (10 + hit.sparse_rank) + 0.25 / (10 + hit.dense_rank)  # type: ignore[operator]
    assert hit.score == pytest.approx(expected)


def test_tfidf_mode_and_chunking() -> None:
    long_text = " ".join(["Kühlkette Temperaturprotokoll"] * 200)
    docs = [Document("long", "Lang", long_text), Document("short", "Kurz", "Zollanmeldung Frist")]
    idx = HybridIndex(docs, RetrievalConfig(sparse_model="tfidf", chunk_size=50))
    assert len(idx._chunks) > 2
    assert idx.search("Temperaturprotokoll", 1)[0].doc_id == "long"
    assert idx.sparse_scores("unbekanntesWort").sum() == 0.0


def test_concept_hash_embedder_is_normalised_and_deterministic() -> None:
    emb = ConceptHashEmbedder()
    a = emb.embed(["Zoll Frist", "customs deadline"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.allclose(a, emb.embed(["Zoll Frist", "customs deadline"]))
    unrelated = emb.embed_one("Haftung Klausel")
    assert float(a[0] @ a[1]) > 0.3 > float(a[0] @ unrelated)  # bilingual concepts share features
    assert emb.embed([]).shape == (0, emb.dim)
    assert np.allclose(emb.embed_one(""), 0.0)
    assert CONCEPT_MAP["zoll"] == CONCEPT_MAP["customs"]


class _ConstantEmbedder:
    dim = 4

    def embed(self, texts: Sequence[str]) -> FloatArray:
        return np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(texts), 1))


def test_pluggable_embedding_provider() -> None:
    docs = [Document("a", "A", "zoll"), Document("b", "B", "haftung")]
    idx = HybridIndex(docs, embedder=_ConstantEmbedder())
    assert idx.search("haftung", 1)[0].doc_id == "b"


def test_index_requires_documents_and_validation_query_type() -> None:
    with pytest.raises(ValueError, match="at least one"):
        HybridIndex([])
    q = ValidationQuery("x", ("P01",))
    assert q.relevant == ("P01",)
    assert not math.isnan(TUNED_RETRIEVAL_CONFIG.dense_weight)
