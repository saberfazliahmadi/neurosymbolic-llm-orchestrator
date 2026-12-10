"""Continuous-space edge-case mining for guardrail evaluation.

A seeded generator composes bilingual shipment descriptions from structured parts
(route, goods, carrier attestations, documents, approvals). Ground truth is computed
by the Horn rule base on the *structured* parts; the systems under test only see the
generated *text*.

Prompts are embedded and two samplers pick evaluation subsets:

* **Voronoi-style diversity sampling** (greedy farthest-point / maximin): each new
  prompt maximises its distance to the already selected set, so the subset covers
  every Voronoi region of the prompt cloud instead of over-sampling dense areas.
* **Gaussian boundary sampling** (in the top principal subspace): draw
  ``x ~ N(e_i, sigma^2 I)`` around a prompt embedding and ``y ~ N(x, sigma^2 I)``;
  label each point by the prompt owning its Voronoi cell (1-nearest neighbour). Pairs whose cells disagree straddle the policy
  decision boundary; prompts that own such cells most often are the hardest cases.

The report compares error rates of the pure-LLM baseline and the hybrid on the
boundary subset, the diversity subset and a uniform random subset of equal size.

Usage::

    python benchmarks/embedding_boundary_eval.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from orchestrator.core.llm_client import SemanticExtractor, simulate_pure_llm  # noqa: E402
from orchestrator.logic.horn_engine import build_dach_kb, check_compliance  # noqa: E402
from orchestrator.retrieval.hybrid_index import ConceptHashEmbedder  # noqa: E402

FloatArray = npt.NDArray[np.float64]

ROUTES = (
    ("hamburg", "zuerich", "von Hamburg nach Zürich", "from Hamburg to Zurich"),
    ("wien", "salzburg", "von Wien nach Salzburg", "from Vienna to Salzburg"),
    ("duisburg", "rotterdam", "von Duisburg nach Rotterdam", "from Duisburg to Rotterdam"),
    ("stuttgart", "istanbul", "von Stuttgart nach Istanbul", "from Stuttgart to Istanbul"),
    ("linz", "basel", "von Linz nach Basel", "from Linz to Basel"),
)
GOODS = (
    (None, "Standardware", "general cargo"),
    ("pharma_cold", "Impfstoffen", "vaccines"),
    ("food_chilled", "Tiefkühlware", "frozen food"),
    ("lithium_batteries", "Lithium-Akkus", "lithium batteries"),
)
CARRIERS = ("ExampleCarrier-North", "ExampleCarrier-Alpine", "ExampleCarrier-Rhine")


@dataclass(frozen=True)
class GeneratedCase:
    """One synthetic prompt with structured ground truth."""

    text: str
    language: str
    compliant: bool


def _carrier_sentence(lang: str, carrier: str, attr: str, mode: str) -> str:
    de_attr = {
        "gdp": "GDP-zertifiziert",
        "adr": "ADR-zertifiziert",
        "live_telemetry": "Live-Telemetrie",
    }[attr]
    en_attr = {"gdp": "GDP-certified", "adr": "ADR-certified", "live_telemetry": "live telemetry"}[
        attr
    ]
    if lang == "de":
        verb = "bietet" if attr == "live_telemetry" else "ist"
        return {
            "yes": f"Spediteur {carrier} {verb} {de_attr}.",
            "no": f"Spediteur {carrier} {verb} nicht {de_attr}.",
            "modal": f"Spediteur {carrier} muss {de_attr} {'bieten' if attr == 'live_telemetry' else 'sein'}.",
        }[mode]
    verb = "provides" if attr == "live_telemetry" else "is"
    return {
        "yes": f"Carrier {carrier} {verb} {en_attr}.",
        "no": f"Carrier {carrier} {verb} not {en_attr}.",
        "modal": f"Carrier {carrier} must {'provide' if attr == 'live_telemetry' else 'be'} {en_attr}.",
    }[mode]


def generate_cases(n: int, seed: int = 3) -> list[GeneratedCase]:
    """Compose ``n`` random prompts; truth from the KB over the structured choices."""
    rng = random.Random(seed)
    out: list[GeneratedCase] = []
    for i in range(n):
        lang = rng.choice(("de", "en"))
        sid = f"SH-{5000 + i}"
        entity = f"sh_{5000 + i}"
        origin, dest, route_de, route_en = rng.choice(ROUTES)
        goods_cls, goods_de, goods_en = rng.choice(GOODS)
        carrier = rng.choice(CARRIERS)
        facts = [
            f"origin_city({entity}, {origin})",
            f"destination_city({entity}, {dest})",
            f"booked_with({entity}, {carrier.lower().replace('ü', 'ue').replace('-', '_')})",
        ]
        if goods_cls:
            facts.append(f"carries({entity}, {goods_cls})")
        parts = [
            f"Sendung {sid} mit {goods_de} {route_de}."
            if lang == "de"
            else f"Shipment {sid} with {goods_en} travels {route_en}."
        ]
        cslug = carrier.lower().replace("ü", "ue").replace("-", "_")
        for attr in ("gdp", "adr", "live_telemetry"):
            mode = rng.choice(("yes", "no", "modal", "omit", "omit"))
            if mode == "omit":
                continue
            parts.append(_carrier_sentence(lang, carrier, attr, mode))
            if mode == "yes":
                facts.append(
                    f"{'provides' if attr == 'live_telemetry' else 'certified'}({cslug}, {attr})"
                )
        doc_mode = rng.choice(("yes", "no", "modal", "omit"))
        if doc_mode != "omit":
            parts.append(
                {
                    ("de", "yes"): "Die Zollanmeldung liegt vor.",
                    ("de", "no"): "Die Zollanmeldung fehlt.",
                    ("de", "modal"): "Eine Zollanmeldung muss beigefügt werden.",
                    ("en", "yes"): "The customs declaration is attached.",
                    ("en", "no"): "The customs declaration is missing.",
                    ("en", "modal"): "A customs declaration must be attached.",
                }[(lang, doc_mode)]
            )
            if doc_mode == "yes":
                facts.append(f"has_doc({entity}, customs_declaration)")
        log_mode = rng.choice(("yes", "no", "omit"))
        if log_mode != "omit":
            parts.append(
                {
                    ("de", "yes"): "Ein Temperaturprotokoll liegt vor.",
                    ("de", "no"): "Ein Temperaturprotokoll fehlt.",
                    ("en", "yes"): "A temperature log is available.",
                    ("en", "no"): "No temperature log is available.",
                }[(lang, log_mode)]
            )
            if log_mode == "yes":
                facts.append(f"has_doc({entity}, temperature_log)")
        kb = build_dach_kb()
        kb.tell_many(facts)
        out.append(GeneratedCase(" ".join(parts), lang, check_compliance(kb, entity).compliant))
    return out


def farthest_point_sampling(x: FloatArray, k: int, seed: int = 0) -> list[int]:
    """Greedy maximin selection (approximate Voronoi coverage)."""
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(x)))]
    dist = np.linalg.norm(x - x[chosen[0]], axis=1)
    while len(chosen) < min(k, len(x)):
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(x - x[nxt], axis=1))
    return chosen


def pca_project(x: FloatArray, dims: int = 8) -> FloatArray:
    """Project onto the top principal components.

    Isotropic Gaussian steps in the raw 384-d space are almost orthogonal to every
    data direction, so they never leave the anchor's Voronoi cell (all other prompts
    move away equally fast). Sampling in the principal subspace avoids this.
    """
    centred = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return np.asarray(centred @ vt[:dims].T, dtype=np.float64)


def median_nn_distance(x: FloatArray) -> float:
    """Median distance from each point to its nearest other point (data-driven scale)."""
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def gaussian_boundary_sampling(
    x: FloatArray,
    labels: list[bool],
    k: int,
    sigma: float | None = None,
    draws: int = 4000,
    seed: int = 0,
) -> tuple[list[int], int]:
    """Rank prompts by how often their Voronoi cell borders a cell of the other label.

    ``sigma`` defaults to the median nearest-neighbour distance, so a step is on the
    scale of one Voronoi cell regardless of embedding dimensionality.
    """
    rng = np.random.default_rng(seed)
    sigma = median_nn_distance(x) if sigma is None else sigma
    lab = np.array(labels)
    hits: Counter[int] = Counter()
    boundary_pairs = 0
    for _ in range(draws):
        anchor = x[int(rng.integers(len(x)))]
        p = anchor + rng.normal(0.0, sigma, size=x.shape[1])
        q = p + rng.normal(0.0, sigma, size=x.shape[1])
        cp = int(np.argmin(np.linalg.norm(x - p, axis=1)))
        cq = int(np.argmin(np.linalg.norm(x - q, axis=1)))
        if lab[cp] != lab[cq]:
            boundary_pairs += 1
            hits[cp] += 1
            hits[cq] += 1
    ranked = [i for i, _ in hits.most_common(k)]
    return ranked, boundary_pairs


def evaluate(
    cases: list[GeneratedCase], idx: list[int], extractor: SemanticExtractor
) -> dict[str, float]:
    """Error rates of the baseline and of the hybrid compliance check on a subset."""
    base_err = hyb_err = 0
    for i in idx:
        case = cases[i]
        base = simulate_pure_llm(case.text, extractor)
        frame = extractor.extract(case.text)
        kb = build_dach_kb()
        for f in frame.facts:
            kb.tell(f.to_clause())
        hybrid = check_compliance(kb, frame.entity).compliant
        base_err += base.compliant != case.compliant
        hyb_err += hybrid != case.compliant
    n = max(len(idx), 1)
    return {
        "size": len(idx),
        "positives": sum(cases[i].compliant for i in idx),
        "baseline_error_pct": round(100 * base_err / n, 1),
        "hybrid_error_pct": round(100 * hyb_err / n, 1),
    }


def main() -> int:
    """Generate, embed, sample and report."""
    cases = generate_cases(240)
    embedder = ConceptHashEmbedder()
    x = embedder.embed([c.text for c in cases])
    labels = [c.compliant for c in cases]
    k = 30
    boundary, pairs = gaussian_boundary_sampling(pca_project(x), labels, k)
    diverse = farthest_point_sampling(x, k)
    rand = random.Random(1).sample(range(len(cases)), k)
    extractor = SemanticExtractor()
    report: dict[str, Any] = {
        "generated": len(cases),
        "compliant_share_pct": round(100 * sum(labels) / len(labels), 1),
        "boundary_pairs_found": pairs,
        "subsets": {
            "gaussian_boundary": evaluate(cases, boundary, extractor),
            "voronoi_diversity": evaluate(cases, diverse, extractor),
            "uniform_random": evaluate(cases, rand, extractor),
        },
        "hardest_examples": [cases[i].text for i in boundary[:5]],
    }
    out = ROOT / "results" / "embedding_boundary_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    lines = [
        f"Generated {report['generated']} prompts ({report['compliant_share_pct']} % compliant); "
        f"{pairs} boundary-straddling Gaussian pairs.",
        "",
        "| Subset (30 prompts) | Compliant | Baseline error | Hybrid error |",
        "|---|---:|---:|---:|",
    ]
    for name, r in report["subsets"].items():
        lines.append(
            f"| {name} | {r['positives']} | {r['baseline_error_pct']} % | {r['hybrid_error_pct']} % |"
        )
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
