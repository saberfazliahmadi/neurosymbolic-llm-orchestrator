"""Reproducible benchmark: pure-LLM baseline vs. neuro-symbolic orchestrator.

Usage::

    python benchmarks/run_benchmark.py                 # results to benchmarks/results/
    python benchmarks/run_benchmark.py --audit-sample  # also regenerate docs/xai_audit_sample.md

Ground truth comes from ``scenarios_de_en.json`` (hand-labelled). Plans are judged by
*simulating* each system's tool sequence on the truth initial state(s), never by the
system's own belief about the world.

Both systems run offline. The baseline is :func:`simulate_pure_llm` (single pass,
frontier tier, no symbolic verification); the hybrid is the full behavior tree with
the deterministic extractor. Costs use the simulated tier price table in
``routing/mdp_router.py``. See the README for what these numbers do and do not show.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from orchestrator.behavior_tree.orchestrator_bt import (  # noqa: E402
    NeuroSymbolicOrchestrator,
    worlds_from_flags,
)
from orchestrator.core.llm_client import SemanticExtractor, simulate_pure_llm  # noqa: E402
from orchestrator.core.schemas import AuditTrace  # noqa: E402
from orchestrator.planning.htn_planner import LOGISTICS_TASKS  # noqa: E402
from orchestrator.planning.strips import (  # noqa: E402
    CARRIER_REGISTRY,
    GroundAction,
    State,
    ground_logistics,
    simulate,
)
from orchestrator.retrieval.hybrid_index import (  # noqa: E402
    TUNED_RETRIEVAL_CONFIG,
    HybridIndex,
    RetrievalConfig,
    ValidationQuery,
    load_policy_corpus,
    mean_reciprocal_rank,
)
from orchestrator.retrieval.tokenizer import BilingualTokenizer, TokenizerConfig  # noqa: E402
from orchestrator.routing.mdp_router import (  # noqa: E402
    call_cost,
    complexity_score,
    success_probability,
)
from orchestrator.search.astar_planner import execute_conditional  # noqa: E402
from orchestrator.search.local_optimizer import (  # noqa: E402
    GeneticAlgorithm,
    SimulatedAnnealing,
    config_to_params,
    retrieval_objective,
)

SCENARIOS = ROOT / "scenarios_de_en.json"
RESULTS_DIR = ROOT / "results"
DECISION_CATEGORIES = ("compliance", "temporal", "ordering", "contingency")

AUDIT_SAMPLE_QUERY = (
    "Die Sendung SH-9001 mit Impfstoffen von Hamburg nach Zürich muss umgeleitet werden. "
    "Der Spediteur ExampleCarrier-North ist GDP-zertifiziert und liefert Live-Telemetrie; "
    "die Zollanmeldung liegt vor. "
    "Das Lieferfenster an Tag 1 ist von 08:00 bis 14:00 und der Rampenslot von 10:00 bis 12:00. "
    "Die Entladung muss innerhalb des Rampenslots erfolgen und der Rampenslot muss vollständig "
    "innerhalb des Lieferfensters liegen. "
    "Sensor validieren, Ersatzspediteur buchen, Rampenslot sperren, Lager informieren und versenden."
)


# --------------------------------------------------------------------------- truth helpers


def truth_worlds(spec: dict[str, Any]) -> list[State]:
    """Initial states implied by the hand-labelled flags."""
    return worlds_from_flags(
        spec["entity"],
        customs_hold=spec["customs_hold"],
        customs_required=spec["customs_required"],
        docs_present=spec["docs_present"],
        firmware_outdated=spec["firmware_outdated"],
        unknown=spec["unknown"],
    )


def truth_goal(spec: dict[str, Any]) -> frozenset[str]:
    """Business goal atoms of the labelled task."""
    return frozenset(g.replace("?s", spec["entity"]) for g in LOGISTICS_TASKS[spec["task"]].goal)


def _certified(final: State, entity: str, certs: Sequence[str]) -> bool:
    prefix = f"assigned({entity},"
    for atom in final:
        if atom.startswith(prefix):
            carrier = atom[len(prefix) : -1]
            if not set(certs) <= CARRIER_REGISTRY.get(carrier, frozenset()):
                return False
    return True


def linear_plan_valid(plan: Sequence[GroundAction], spec: dict[str, Any]) -> bool:
    """A linear plan is valid iff it executes and reaches the goal in *every* truth world."""
    goal = truth_goal(spec)
    for world in truth_worlds(spec):
        ok, final, _ = simulate(world, plan)
        if (
            not ok
            or not goal <= final
            or not _certified(final, spec["entity"], spec["required_certifications"])
        ):
            return False
    return True


def names_to_actions(names: Sequence[str], entity: str) -> list[GroundAction] | None:
    """Resolve ground action names against the full logistics domain."""
    by_name = {a.name: a for a in ground_logistics(entity)}
    out = [by_name.get(n) for n in names]
    return None if any(a is None for a in out) else [a for a in out if a is not None]


def baseline_plan(tool_schemas: Sequence[str], entity: str) -> list[GroundAction]:
    """Ground mention-ordered schema names with the first binding (what a chain would call)."""
    actions = ground_logistics(entity)
    plan: list[GroundAction] = []
    for schema in tool_schemas:
        match = next((a for a in actions if a.name.startswith(schema + "(")), None)
        if match is not None:
            plan.append(match)
    return plan


def hybrid_plan_valid(trace: AuditTrace, spec: dict[str, Any]) -> bool:
    """Validate the orchestrator's plan (conditional if it produced one) on truth worlds."""
    if trace.plan is None:
        return False
    entity = spec["entity"]
    if trace.plan.contingency is not None:
        actions = ground_logistics(entity)
        goal = truth_goal(spec)
        return all(
            execute_conditional(trace.plan.contingency, w, actions, goal)
            for w in truth_worlds(spec)
        )
    ordered = sorted(trace.plan.steps, key=lambda s: (s.stage, s.step_id))
    plan = names_to_actions([s.action for s in ordered], entity)
    return plan is not None and linear_plan_valid(plan, spec)


def has_proof(trace: AuditTrace, category: str) -> bool:
    """True if the decision for this category is backed by a machine-checkable artefact."""
    if category == "compliance":
        c = trace.compliance
        return c is not None and all(
            r.required_because is not None and (not r.satisfied or r.satisfied_because is not None)
            for r in c.requirements
        )
    if category == "temporal":
        t = trace.temporal
        return t is not None and (t.consistent or t.conflict is not None) and bool(t.network)
    p = trace.plan
    return p is not None and (bool(p.causal_links) or p.contingency is not None)


# --------------------------------------------------------------------------- run


@dataclass
class ScenarioResult:
    """Per-scenario outcome for both systems."""

    scenario_id: str
    category: str
    language: str
    hybrid_correct: bool | None
    baseline_correct: bool | None
    hybrid_proof: bool
    hybrid_tier: str
    hybrid_llm_usd: float
    frontier_llm_usd: float
    hybrid_success_p: float
    frontier_success_p: float
    hybrid_ms: float
    baseline_ms: float
    outcome: str
    detail: dict[str, Any] = field(default_factory=dict)


def naive_index() -> HybridIndex:
    """Sparse-only BM25 without decompounding, folding-aware stemming or dense fusion."""
    docs, _ = load_policy_corpus()
    tok = BilingualTokenizer(TokenizerConfig(decompound=False, apply_stemming=False))
    return HybridIndex(docs, RetrievalConfig(dense_weight=0.0), tokenizer=tok)


def run(scenarios: list[dict[str, Any]]) -> tuple[list[ScenarioResult], dict[str, Any]]:
    """Evaluate every scenario; returns per-scenario rows and aggregate metrics."""
    orch = NeuroSymbolicOrchestrator()
    hybrid_index = orch.index
    naive = naive_index()
    extractor = SemanticExtractor()
    orch.run("Warm-up Anfrage für Sendung SH-1 von Hamburg nach Wien.")  # JIT caches, regex compile
    rows: list[ScenarioResult] = []
    for sc in scenarios:
        query, cat, truth = sc["query"], sc["category"], sc["truth"]
        t0 = time.perf_counter()
        trace = orch.run(query)
        hybrid_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        base = simulate_pure_llm(query, extractor)
        baseline_ms = (time.perf_counter() - t0) * 1000
        detail: dict[str, Any] = {}
        hybrid_ok: bool | None = None
        base_ok: bool | None = None
        if cat == "compliance":
            verdict = trace.compliance.compliant if trace.compliance else None
            hybrid_ok = verdict == truth["compliant"]
            base_ok = base.compliant == truth["compliant"]
            detail = {"truth": truth["compliant"], "hybrid": verdict, "baseline": base.compliant}
        elif cat == "temporal":
            verdict = trace.temporal.consistent if trace.temporal else None
            hybrid_ok = verdict == truth["temporal_consistent"]
            base_ok = base.temporal_consistent == truth["temporal_consistent"]
            detail = {
                "truth": truth["temporal_consistent"],
                "hybrid": verdict,
                "baseline": base.temporal_consistent,
            }
        elif cat in ("ordering", "contingency"):
            spec = truth["plan"]
            hybrid_ok = hybrid_plan_valid(trace, spec)
            bplan = baseline_plan(base.plan, spec["entity"])
            base_ok = linear_plan_valid(bplan, spec)
            detail = {
                "hybrid_stages": trace.plan.stages if trace.plan else None,
                "hybrid_contingency": trace.plan.contingency is not None if trace.plan else False,
                "baseline_plan": [a.name for a in bplan],
            }
        else:
            relevant = set(truth["relevant_docs"])
            hyb = [h.doc_id for h in hybrid_index.search(query, top_k=10)]
            nai = [h.doc_id for h in naive.search(query, top_k=10)]
            hybrid_ok = bool(hyb) and hyb[0] in relevant
            base_ok = bool(nai) and nai[0] in relevant
            detail = {
                "hybrid_top3": hyb[:3],
                "naive_bm25_top3": nai[:3],
                "hybrid_rr": _reciprocal_rank(hyb, relevant),
                "naive_rr": _reciprocal_rank(nai, relevant),
            }
        features = extractor.extract(query).complexity
        difficulty = complexity_score(features)
        tier = trace.routing.tier if trace.routing else "frontier_reasoning"
        frontier_usd, _, _ = call_cost("frontier_reasoning", features.token_length)
        rows.append(
            ScenarioResult(
                scenario_id=sc["id"],
                category=cat,
                language=sc["language"],
                hybrid_correct=hybrid_ok,
                baseline_correct=base_ok,
                hybrid_proof=has_proof(trace, cat) if cat in DECISION_CATEGORIES else False,
                hybrid_tier=tier,
                hybrid_llm_usd=trace.cost.llm_usd if trace.cost else 0.0,
                frontier_llm_usd=frontier_usd,
                hybrid_success_p=success_probability(tier, difficulty),
                frontier_success_p=success_probability("frontier_reasoning", difficulty),
                hybrid_ms=hybrid_ms,
                baseline_ms=baseline_ms,
                outcome=trace.outcome,
                detail=detail,
            )
        )
    return rows, aggregate(rows)


def _reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    return next((1.0 / i for i, d in enumerate(ranked, start=1) if d in relevant), 0.0)


def _rate(values: Sequence[bool | None]) -> float:
    vals = [bool(v) for v in values]
    return 100.0 * sum(vals) / len(vals) if vals else 0.0


def aggregate(rows: list[ScenarioResult]) -> dict[str, Any]:
    """Headline metrics."""

    def by(cat: str) -> list[ScenarioResult]:
        return [r for r in rows if r.category == cat]

    temporal_rows = by("temporal")
    contradictions = [r for r in temporal_rows if r.detail["truth"] is False]
    plan_rows = by("ordering") + by("contingency")
    decision_rows = [r for r in rows if r.category in DECISION_CATEGORIES]
    hybrid_usd = sum(r.hybrid_llm_usd for r in rows)
    frontier_usd = sum(r.frontier_llm_usd for r in rows)
    ms = sorted(r.hybrid_ms for r in rows)
    tiers = {
        t: sum(1 for r in rows if r.hybrid_tier == t)
        for t in ("small_local", "mid_tier", "frontier_reasoning")
    }
    return {
        "scenarios": len(rows),
        "compliance_accuracy": {
            "baseline": _rate([r.baseline_correct for r in by("compliance")]),
            "hybrid": _rate([r.hybrid_correct for r in by("compliance")]),
        },
        "temporal_detection_rate": {
            "baseline": _rate([r.detail["baseline"] is False for r in contradictions]),
            "hybrid": _rate([r.detail["hybrid"] is False for r in contradictions]),
        },
        "temporal_accuracy": {
            "baseline": _rate([r.baseline_correct for r in temporal_rows]),
            "hybrid": _rate([r.hybrid_correct for r in temporal_rows]),
        },
        "valid_plan_rate": {
            "baseline": _rate([r.baseline_correct for r in plan_rows]),
            "hybrid": _rate([r.hybrid_correct for r in plan_rows]),
        },
        "proof_coverage": {
            "baseline": 0.0,
            "hybrid": _rate([r.hybrid_proof for r in decision_rows]),
        },
        "retrieval_hit_at_1": {
            "baseline": _rate([r.baseline_correct for r in by("retrieval_routing")]),
            "hybrid": _rate([r.hybrid_correct for r in by("retrieval_routing")]),
        },
        "retrieval_mrr": {
            "baseline": round(
                statistics.mean(r.detail["naive_rr"] for r in by("retrieval_routing")), 4
            ),
            "hybrid": round(
                statistics.mean(r.detail["hybrid_rr"] for r in by("retrieval_routing")), 4
            ),
        },
        "llm_cost_usd": {"baseline": round(frontier_usd, 6), "hybrid": round(hybrid_usd, 6)},
        "cost_reduction_pct": round(100.0 * (1 - hybrid_usd / frontier_usd), 2)
        if frontier_usd
        else 0.0,
        "expected_first_pass_success": {
            "baseline": round(100 * statistics.mean(r.frontier_success_p for r in rows), 2),
            "hybrid": round(100 * statistics.mean(r.hybrid_success_p for r in rows), 2),
        },
        "tier_mix": tiers,
        "overhead_ms": {
            "mean": round(statistics.mean(ms), 2),
            "median": round(statistics.median(ms), 2),
            "p95": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 2),
            "baseline_mean": round(statistics.mean(r.baseline_ms for r in rows), 2),
        },
    }


def to_markdown(metrics: dict[str, Any], rows: list[ScenarioResult]) -> str:
    """Render the headline table plus per-scenario details."""
    m = metrics

    def pct(key: str) -> tuple[str, str]:
        return f"{m[key]['baseline']:.1f} %", f"{m[key]['hybrid']:.1f} %"

    lines = [
        "| Metric | Pure LLM baseline | Neuro-symbolic orchestrator |",
        "|---|---:|---:|",
        "| Compliance verification accuracy (6) | {} | {} |".format(*pct("compliance_accuracy")),
        "| Temporal contradiction detection rate (4 contradictory of 6) | {} | {} |".format(
            *pct("temporal_detection_rate")
        ),
        "| Temporal verdict accuracy (6) | {} | {} |".format(*pct("temporal_accuracy")),
        "| Conflict-free valid tool plan rate (12) | {} | {} |".format(*pct("valid_plan_rate")),
        "| Explainable audit proof coverage (24 decisions) | {} | {} |".format(
            *pct("proof_coverage")
        ),
        "| Held-out compound-query retrieval Hit@1 (6, naive BM25 vs hybrid) | {} | {} |".format(
            *pct("retrieval_hit_at_1")
        ),
        f"| Held-out compound-query retrieval MRR@10 | {m['retrieval_mrr']['baseline']:.3f} | {m['retrieval_mrr']['hybrid']:.3f} |",
        f"| Simulated LLM spend, 30 requests (USD) | {m['llm_cost_usd']['baseline']:.4f} | {m['llm_cost_usd']['hybrid']:.4f} |",
        f"| Simulated token/API cost reduction via RL router | - | {m['cost_reduction_pct']:.1f} % |",
        f"| Simulated expected first-pass success (router quality model) | {m['expected_first_pass_success']['baseline']:.1f} % | {m['expected_first_pass_success']['hybrid']:.1f} % |",
        f"| Avg. end-to-end orchestration overhead (ms, excl. LLM latency) | {m['overhead_ms']['baseline_mean']:.2f} | {m['overhead_ms']['mean']:.2f} (p95 {m['overhead_ms']['p95']:.2f}) |",
        "",
        f"Router tier mix: {m['tier_mix']}",
        "",
        "Retrieval ablation (MRR@10):",
        "",
        "| Configuration | Validation (24, tuning set) | Held-out compound queries (6) |",
        "|---|---:|---:|",
        *[
            f"| {name} | {m['retrieval_tuning']['validation_mrr'][name]:.3f} | {m['retrieval_tuning']['held_out_mrr'][name]:.3f} |"
            for name in m["retrieval_tuning"]["validation_mrr"]
        ],
        "",
        "Hyper-parameter search on the validation set: SA {sa[initial]} -> {sa[best]} ({sa[evaluations]} evals), "
        "GA {ga[initial]} -> {ga[best]} ({ga[evaluations]} evals).".format(
            sa=m["retrieval_tuning"]["simulated_annealing"],
            ga=m["retrieval_tuning"]["genetic_algorithm"],
        ),
        "",
        "| Scenario | Category | Lang | Baseline | Hybrid | Tier | Outcome |",
        "|---|---|---|:---:|:---:|---|---|",
    ]
    mark = {True: "pass", False: "FAIL", None: "-"}
    for r in rows:
        lines.append(
            f"| {r.scenario_id} | {r.category} | {r.language} | {mark[r.baseline_correct]} | "
            f"{mark[r.hybrid_correct]} | {r.hybrid_tier} | {r.outcome} |"
        )
    return "\n".join(lines) + "\n"


def write_audit_sample(orch: NeuroSymbolicOrchestrator, path: Path) -> None:
    """Regenerate ``docs/xai_audit_sample.md`` from a real run."""
    trace = orch.run(AUDIT_SAMPLE_QUERY)
    data = json.loads(trace.model_dump_json(exclude_none=True))
    # Keep the doc readable: proof trees in full, BT trace truncated.
    data["behavior_tree"] = [
        *data["behavior_tree"][:12],
        {"note": f"... {len(trace.behavior_tree) - 12} more ticks"},
    ]
    lines = [
        "# XAI Audit Sample",
        "",
        "Generated by `python benchmarks/run_benchmark.py --audit-sample` from a real orchestrator run "
        "(deterministic extractor, offline). Timestamps and request ids differ per run.",
        "",
        "## Request",
        "",
        f"> {AUDIT_SAMPLE_QUERY}",
        "",
        f"**Outcome:** `{trace.outcome}`  |  **Routed tier:** `{trace.routing.tier if trace.routing else '-'}`",
        "",
        "## Human-readable decision log",
        "",
        *[f"{i + 1}. {e}" for i, e in enumerate(trace.explanation)],
        "",
        "## Proof trees (Horn backward chaining)",
        "",
    ]
    if trace.compliance:
        for req in trace.compliance.requirements:
            lines += [
                f"### Obligation `{req.requirement}` - {'satisfied' if req.satisfied else 'NOT satisfied'}",
                "",
                "```text",
            ]
            lines += _render_proof(req.required_because.model_dump(), 0, "required because")
            if req.satisfied_because:
                lines += _render_proof(req.satisfied_because.model_dump(), 0, "satisfied because")
            lines += ["```", ""]
    if trace.temporal:
        lines += ["## Allen interval network (after path consistency)", "", "```text"]
        lines += [
            f"{edge:<40} {{{', '.join(rels)}}}" for edge, rels in trace.temporal.network.items()
        ]
        lines += ["```", ""]
    if trace.plan:
        p = trace.plan
        lines += ["## POP DAG and parallel stages", "", "```mermaid", "graph LR"]
        names = {s.step_id: s.action for s in p.steps}
        for sid, name in names.items():
            lines.append(f'  s{sid}["{name}"]')
        for link in p.causal_links:
            if link.producer in names and link.consumer in names:
                lines.append(f'  s{link.producer} -- "{link.condition}" --> s{link.consumer}')
        lines += ["```", "", "| Stage | Parallel tool calls |", "|---:|---|"]
        lines += [f"| {i} | {', '.join(stage)} |" for i, stage in enumerate(p.stages)]
        lines += [
            "",
            f"HTN reference sequence (cost {p.htn_cost}): {' -> '.join(p.htn_sequence)}",
            "",
            f"A*-optimised weighted cost: {p.optimized_cost}; critical-path latency: {p.critical_path_latency_s} s; "
            f"all linearisations valid: {p.all_linearizations_valid}",
            "",
        ]
    if trace.cost:
        c = trace.cost
        lines += [
            "## Cost breakdown",
            "",
            "| Item | Value |",
            "|---|---:|",
            f"| LLM spend (routed) | {c.llm_usd:.6f} USD |",
            f"| LLM spend if frontier-only | {c.frontier_only_llm_usd:.6f} USD |",
            f"| Tool spend | {c.tools_usd:.4f} USD |",
            f"| Tokens in / out | {c.tokens_in} / {c.tokens_out} |",
            "",
        ]
    lines += [
        "## Full JSON audit trace (BT ticks truncated)",
        "",
        "```json",
        json.dumps(data, indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _render_proof(node: dict[str, Any], depth: int, label: str = "") -> list[str]:
    subst = ", ".join(f"{k}={v}" for k, v in node["substitution"].items())
    head = f"{label}: " if label else ""
    line = "  " * depth + f"{head}{node['goal']}  [{node['rule']}{'; ' + subst if subst else ''}]"
    out = [line]
    for child in node["children"]:
        out += _render_proof(child, depth + 1)
    return out


def tuning_report(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    """Re-run SA and GA on the validation queries; score default vs. tuned on held-out queries."""
    docs, validation = load_policy_corpus()
    objective = retrieval_objective(docs, validation)
    start = config_to_params(RetrievalConfig())
    sa = SimulatedAnnealing().optimize(objective, start)
    ga = GeneticAlgorithm().optimize(objective, start)
    held_out = [
        ValidationQuery(s["query"], tuple(s["truth"]["relevant_docs"]))
        for s in scenarios
        if s["category"] == "retrieval_routing"
    ]
    configs = {
        "naive_bm25": naive_index(),
        "sparse_decompounded": HybridIndex(docs, RetrievalConfig(dense_weight=0.0)),
        "hybrid_default": HybridIndex(docs, RetrievalConfig()),
        "hybrid_tuned": HybridIndex(docs, TUNED_RETRIEVAL_CONFIG),
    }
    return {
        "validation_queries": len(validation),
        "simulated_annealing": {
            "initial": round(sa.initial_score, 4),
            "best": round(sa.best_score, 4),
            "evaluations": sa.evaluations,
            "best_params": {k: round(v, 3) for k, v in sa.best_params.items()},
            "history": [round(h, 4) for h in sa.history],
        },
        "genetic_algorithm": {
            "initial": round(ga.initial_score, 4),
            "best": round(ga.best_score, 4),
            "evaluations": ga.evaluations,
            "best_params": {k: round(v, 3) for k, v in ga.best_params.items()},
            "history": [round(h, 4) for h in ga.history],
        },
        "validation_mrr": {
            k: round(mean_reciprocal_rank(ix, validation), 4) for k, ix in configs.items()
        },
        "held_out_mrr": {
            k: round(mean_reciprocal_rank(ix, held_out), 4) for k, ix in configs.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--audit-sample", action="store_true", help="regenerate docs/xai_audit_sample.md"
    )
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    scenarios = json.loads(SCENARIOS.read_text("utf-8"))["scenarios"]
    rows, metrics = run(scenarios)
    metrics["retrieval_tuning"] = tuning_report(scenarios)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark_results.json").write_text(
        json.dumps(
            {"metrics": metrics, "scenarios": [asdict(r) for r in rows]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    md = to_markdown(metrics, rows)
    (args.out / "benchmark_results.md").write_text(md, encoding="utf-8", newline="\n")
    sys.stdout.write(md)
    if args.audit_sample:
        write_audit_sample(
            NeuroSymbolicOrchestrator(), ROOT.parent / "docs" / "xai_audit_sample.md"
        )
        sys.stdout.write("\nwrote docs/xai_audit_sample.md\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
