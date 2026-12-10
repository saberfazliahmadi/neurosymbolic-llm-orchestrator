"""Curated demo scenarios and the pure-LLM vs. neuro-symbolic comparison.

Everything the embedded console shows is computed here, in Python: the browser
only calls HTTP endpoints and renders the typed payloads below. The baseline is
the offline pure-LLM simulation from :func:`simulate_pure_llm`; every failure
reported against it is established by a symbolic check (Horn proof, Allen
path-consistency or STRIPS execution in every possible world), never asserted.
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

from orchestrator.behavior_tree.orchestrator_bt import (
    NeuroSymbolicOrchestrator,
    worlds_from_extraction,
)
from orchestrator.core.llm_client import simulate_pure_llm
from orchestrator.core.schemas import AuditTrace, ExtractionResult, Language, Tier
from orchestrator.logic.horn_engine import build_dach_kb
from orchestrator.planning.htn_planner import LOGISTICS_TASKS
from orchestrator.planning.strips import GroundAction, ground_logistics
from orchestrator.retrieval.corpus_stats import CorpusAnalyzer
from orchestrator.retrieval.hybrid_index import load_policy_corpus
from orchestrator.retrieval.tokenizer import BilingualTokenizer, decompound
from orchestrator.routing.mdp_router import call_cost

# --------------------------------------------------------------------------- models


class DemoScenario(BaseModel):
    """One curated, one-click scenario for the console."""

    id: str
    title: str
    subtitle: str
    category: Literal["compliance", "temporal", "planning", "ordering", "contingency", "retrieval"]
    language: Language
    query: str
    skills_highlighted: list[str]


FailureKind = Literal["compliance", "temporal", "ordering", "contingency", "grounding", "audit"]


class BaselineFailure(BaseModel):
    """A concrete defect of the pure-LLM answer, found by a symbolic verifier."""

    kind: FailureKind
    title: str
    detail: str


class BaselineResult(BaseModel):
    """Structured outcome of the frontier-only, single-pass baseline."""

    verdict: Literal["approve_and_execute", "escalate", "answer_directly"]
    decision_summary: str
    rationale: str
    compliant: bool
    temporal_consistent: bool
    plan: list[str]
    plan_executable: bool | None = Field(
        description="Whether the mention-ordered tool chain runs in every possible world "
        "(None when no tools were requested)."
    )
    tier: Tier = "frontier_reasoning"
    cost_usd: float
    failures: list[BaselineFailure]
    agrees_with_verifier: bool


class CompoundSplit(BaseModel):
    """A German compound and its lexicon constituents."""

    token: str
    parts: list[str]


class TokenizationPreview(BaseModel):
    """What the bilingual tokenizer makes of the query."""

    raw_tokens: list[str]
    index_terms: list[str]
    compounds: list[CompoundSplit]
    compound_density: float


class CorpusSummary(BaseModel):
    """Compact Zipf / Heaps fit of the bundled policy corpus."""

    documents: int
    total_tokens: int
    vocabulary_size: int
    zipf_exponent: float
    zipf_r_squared: float
    heaps_k: float
    heaps_beta: float
    heaps_r_squared: float


class CompareResponse(BaseModel):
    """Side-by-side result returned by ``POST /v1/demo/compare``."""

    audit: AuditTrace
    baseline: BaselineResult
    orchestrator_summary: str
    overhead_ms: float
    llm_cost_saved_pct: float | None
    retrieval_snippets: dict[str, str]
    tokenization_preview: TokenizationPreview
    corpus_summary: CorpusSummary


# --------------------------------------------------------------------------- scenarios

DEMO_SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        id="de-cold-chain-hitl",
        title="Kühlkette & Zoll: Compliance-Verstoß",
        subtitle="Impfstoffe Hamburg → Zürich: Zollpflicht und Temperaturprotokoll fehlen.",
        category="compliance",
        language="de",
        query=(
            "Die Kühlsendung SH-1042 mit Impfstoffen geht von Hamburg nach Zürich und muss "
            "umgeleitet werden. Der Spediteur ExampleCarrier-North ist GDP-zertifiziert. Ein lückenloses "
            "Temperaturprotokoll muss für die gesamte Strecke vorgelegt werden. Bitte Sensor "
            "validieren, Ersatzspediteur buchen, Rampenslot sperren, Lager informieren und versenden."
        ),
        skills_highlighted=["Horn Logic", "XAI Proof", "HITL"],
    ),
    DemoScenario(
        id="de-temporal-sla-conflict",
        title="SLA-Widerspruch im Rampenslot",
        subtitle="Zollinspektion, Entladung und Rampenslot widersprechen sich transitiv.",
        category="temporal",
        language="de",
        query=(
            "Die Zollinspektion muss vor der Entladung abgeschlossen sein. Die Entladung muss "
            "innerhalb des Rampenslots erfolgen. Der Rampenslot ist am Tag 2 von 09:00 bis 11:00 "
            "gebucht, und die Zollinspektion ist am Tag 2 von 10:00 bis 12:00 angesetzt."
        ),
        skills_highlighted=["Allen Algebra", "Path Consistency", "HITL"],
    ),
    DemoScenario(
        id="de-parallel-reroute",
        title="Umleitung mit paralleler Tool-Ausführung",
        subtitle="Gültige Kühlketten-Umleitung: HTN + A* + POP parallelisieren unabhängige Tools.",
        category="planning",
        language="de",
        query=(
            "Die Sendung SH-9001 mit Impfstoffen von Hamburg nach Zürich muss umgeleitet werden. "
            "Der Spediteur ExampleCarrier-North ist GDP-zertifiziert und liefert Live-Telemetrie; die "
            "Zollanmeldung liegt vor. Bitte versenden, sobald der Ersatzspediteur gebucht ist, "
            "außerdem Rampenslot sperren, Lager informieren und den Sensor validieren."
        ),
        skills_highlighted=["HTN", "A* Search", "POP Stages"],
    ),
    DemoScenario(
        id="en-interacting-subgoals",
        title="Interacting subgoals in an invoice dispute",
        subtitle="Customs release, invoice correction and credit note: only one safe order.",
        category="ordering",
        language="en",
        query=(
            "Shipment SH-7002 from Linz to Milan is on customs hold because of a wrong customs "
            "value. Correct the invoice first, then post the credit note and finally release "
            "the customs hold."
        ),
        skills_highlighted=["POP", "Causal Links", "Tool Ordering"],
    ),
    DemoScenario(
        id="en-contingency-customs",
        title="Unknown customs hold: sense, then branch",
        subtitle="Partial observability: inspect first, then IF hold → clear, ELSE → proceed.",
        category="contingency",
        language="en",
        query=(
            "For shipment SH-8005 from Frankfurt to Basel it is unknown whether a customs hold "
            "exists. Dispatch first and file the customs clearance afterwards if needed; "
            "validate the sensor, reserve a backup carrier, lock a dock slot and notify the "
            "warehouse."
        ),
        skills_highlighted=["AND-OR Search", "Belief States", "Contingency"],
    ),
    DemoScenario(
        id="de-compound-policy-routing",
        title="Komposita-Policyfrage & RL-Routing",
        subtitle="Zerlegung deutscher Komposita, hybrides RRF-Retrieval, günstige Modellstufe.",
        category="retrieval",
        language="de",
        query=(
            "Welche Pflichten nennt der Kühlkettenüberwachungsvertrag für die "
            "Temperaturaufzeichnung während der Gefahrgutbeförderung, und welche "
            "Zollabfertigungsfrist gilt bei Exporten in die Schweiz?"
        ),
        skills_highlighted=["Decompounding", "Hybrid RRF", "RL Routing"],
    ),
)


# --------------------------------------------------------------------------- cached corpus data


@lru_cache(maxsize=1)
def corpus_summary() -> CorpusSummary:
    """Zipf / Heaps fit of the bundled corpus (computed once per process)."""
    docs = load_policy_corpus()[0]
    analyzer = CorpusAnalyzer([f"{d.title}. {d.text}" for d in docs])
    z = analyzer.zipf()
    h = analyzer.heaps()
    return CorpusSummary(
        documents=len(docs),
        total_tokens=z.total_tokens,
        vocabulary_size=z.vocabulary_size,
        zipf_exponent=round(z.exponent, 4),
        zipf_r_squared=round(z.r_squared, 4),
        heaps_k=round(h.k, 4),
        heaps_beta=round(h.beta, 4),
        heaps_r_squared=round(h.r_squared, 4),
    )


@lru_cache(maxsize=1)
def _policy_snippets() -> dict[str, str]:
    snippets: dict[str, str] = {}
    for doc in load_policy_corpus()[0]:
        text = " ".join(doc.text.split())
        snippets[doc.doc_id] = text if len(text) <= 240 else text[:237].rsplit(" ", 1)[0] + " …"
    return snippets


# --------------------------------------------------------------------------- tokenization


def tokenization_preview(
    query: str, tokenizer: BilingualTokenizer | None = None
) -> TokenizationPreview:
    """Surface tokens, index terms and every decomposable German compound in ``query``."""
    tok = tokenizer or BilingualTokenizer()
    raw = tok.raw_tokens(query)
    seen: set[str] = set()
    compounds: list[CompoundSplit] = []
    for token in raw:
        if token in seen or not token.isalpha():
            continue
        seen.add(token)
        parts = decompound(token)
        if parts:
            compounds.append(CompoundSplit(token=token, parts=list(parts)))
    return TokenizationPreview(
        raw_tokens=raw,
        index_terms=tok.tokenize(query),
        compounds=compounds,
        compound_density=round(tok.compound_density(query), 4),
    )


# --------------------------------------------------------------------------- baseline audit


def _ground_mentioned(tools: list[str], entity: str) -> list[GroundAction]:
    """Ground mention-ordered tool schemas with their first binding, as a naive chain would."""
    actions = ground_logistics(entity)
    plan: list[GroundAction] = []
    for schema in tools:
        match = next((a for a in actions if a.name.startswith(schema + "(")), None)
        if match is not None:
            plan.append(match)
    return plan


def _world_label(world: frozenset[str], frame: ExtractionResult) -> str:
    if not frame.unknown_fluents:
        return "the stated world"
    flags = [
        f"{fluent}={'true' if f'{fluent}({frame.entity})' in world else 'false'}"
        for fluent in frame.unknown_fluents
    ]
    return "the world where " + ", ".join(flags)


def _check_plan(
    frame: ExtractionResult, tools: list[str]
) -> tuple[bool | None, list[BaselineFailure]]:
    """Execute the baseline's tool chain in every world consistent with the extraction."""
    if frame.goal_task is None or frame.goal_task not in LOGISTICS_TASKS or not tools:
        return None, []
    kb = build_dach_kb()
    for fact in frame.facts:
        kb.tell(fact.to_clause())
    worlds = worlds_from_extraction(frame, kb)
    plan = _ground_mentioned(tools, frame.entity)
    goal = frozenset(g.replace("?s", frame.entity) for g in LOGISTICS_TASKS[frame.goal_task].goal)
    kind: FailureKind = "contingency" if frame.unknown_fluents else "ordering"
    failures: list[BaselineFailure] = []
    seen: set[str] = set()
    for world in worlds:
        state = world
        problem: str | None = None
        for i, action in enumerate(plan, start=1):
            if not action.applicable(state):
                missing = sorted(action.pre - state)
                blocked = sorted(action.neg_pre & state)
                reasons = []
                if missing:
                    reasons.append(f"precondition(s) {', '.join(missing)} not yet established")
                if blocked:
                    reasons.append(f"blocked by {', '.join(blocked)}")
                problem = f"Step {i} {action.name} cannot run: {'; '.join(reasons)}"
                break
            state = action.apply(state)
        if problem is None and not goal <= state:
            problem = f"Chain ends without reaching goal {', '.join(sorted(goal - state))}"
        if problem is not None and problem not in seen:
            seen.add(problem)
            title = (
                "Commits to one linear plan under uncertainty"
                if kind == "contingency"
                else "Tool-ordering precondition violated"
            )
            failures.append(
                BaselineFailure(
                    kind=kind, title=title, detail=f"In {_world_label(world, frame)}: {problem}."
                )
            )
    return not failures, failures[:3]


def evaluate_baseline(query: str, audit: AuditTrace) -> BaselineResult:
    """Run the pure-LLM baseline and check its answer against the symbolic verifiers."""
    answer = simulate_pure_llm(query)
    frame = audit.extraction
    failures: list[BaselineFailure] = []
    is_question = frame is not None and frame.intent == "question"

    if audit.compliance is not None:
        unmet = [r for r in audit.compliance.requirements if not r.satisfied]
        if answer.compliant and unmet:
            for req in unmet:
                failures.append(
                    BaselineFailure(
                        kind="compliance",
                        title=f"Missed obligation: {req.requirement}",
                        detail=(
                            f"{req.required_because.goal} is derived by rule "
                            f"{req.required_because.rule}, but no satisfying evidence is provable. "
                            "The pure LLM approved anyway."
                        ),
                    )
                )
        elif not answer.compliant and not unmet:
            failures.append(
                BaselineFailure(
                    kind="compliance",
                    title="False compliance alarm",
                    detail="Every derived obligation is provably satisfied, yet the pure LLM rejected the case.",
                )
            )

    if audit.temporal is not None:
        if answer.temporal_consistent and not audit.temporal.consistent:
            conflict = audit.temporal.conflict
            detail = (
                f"No Allen relation between {conflict.source} and {conflict.target} satisfies all "
                f"constraints ({'; '.join(conflict.contributing_constraints)})."
                if conflict
                else "Path-consistency empties a relation of the interval network."
            )
            failures.append(
                BaselineFailure(
                    kind="temporal", title="Missed transitive SLA conflict", detail=detail
                )
            )
        elif not answer.temporal_consistent and audit.temporal.consistent:
            failures.append(
                BaselineFailure(
                    kind="temporal",
                    title="False temporal alarm",
                    detail="The interval network is path-consistent and a consistent scenario exists.",
                )
            )

    plan_ok: bool | None = None
    if frame is not None and not is_question:
        plan_ok, plan_failures = _check_plan(frame, answer.plan)
        failures.extend(plan_failures)

    if is_question:
        cited = ", ".join(h.doc_id for h in audit.retrieval) or "none"
        failures.append(
            BaselineFailure(
                kind="grounding",
                title="Ungrounded answer from parametric memory",
                detail=f"No policy is retrieved or cited; the orchestrator grounds its answer in {cited}.",
            )
        )
    failures.append(
        BaselineFailure(
            kind="audit",
            title="No machine-checkable proof",
            detail="The verdict carries no proof tree, constraint network or plan verification "
            "that an auditor could replay (the kind of record-keeping EU AI Act Art. 12 describes).",
        )
    )

    if is_question:
        verdict: Literal["approve_and_execute", "escalate", "answer_directly"] = "answer_directly"
        summary = "Answers the policy question directly with the frontier model, without sources."
    elif not answer.compliant or not answer.temporal_consistent:
        verdict = "escalate"
        summary = "Flags an explicitly stated issue and stops the case."
    else:
        verdict = "approve_and_execute"
        summary = (
            f"Approves the case and calls {len(answer.plan)} tool(s) in the order they were "
            "mentioned, without checking preconditions."
            if answer.plan
            else "Approves the case; no tool calls requested."
        )

    if audit.cost is not None:
        cost = audit.cost.frontier_only_llm_usd
    else:
        cost = call_cost("frontier_reasoning", len(BilingualTokenizer().raw_tokens(query)))[0]

    substantive = [f for f in failures if f.kind not in {"audit", "grounding"}]
    return BaselineResult(
        verdict=verdict,
        decision_summary=summary,
        rationale=answer.rationale,
        compliant=answer.compliant,
        temporal_consistent=answer.temporal_consistent,
        plan=list(answer.plan),
        plan_executable=plan_ok,
        cost_usd=round(cost, 6),
        failures=failures,
        agrees_with_verifier=not substantive,
    )


# --------------------------------------------------------------------------- orchestrator summary


def summarize_audit(audit: AuditTrace) -> str:
    """One-paragraph executive summary of the orchestrator's decision."""
    tier = audit.routing.tier if audit.routing else "n/a"
    if audit.outcome == "escalated_to_human":
        reasons: list[str] = []
        if audit.compliance is not None:
            unmet = [r.requirement for r in audit.compliance.requirements if not r.satisfied]
            if unmet:
                reasons.append("unmet obligations " + ", ".join(unmet))
        if audit.temporal is not None and not audit.temporal.consistent:
            conflict = audit.temporal.conflict
            reasons.append(
                f"a temporal contradiction between {conflict.source} and {conflict.target}"
                if conflict
                else "a temporal contradiction"
            )
        why = " and ".join(reasons) or "a failed safety check"
        return (
            f"Blocked before any tool ran: the symbolic layer proved {why}. "
            "The case was escalated to a human reviewer with the full proof attached."
        )
    if audit.extraction is not None and audit.extraction.intent == "question":
        cited = ", ".join(h.doc_id for h in audit.retrieval)
        return (
            f"Policy question answered on the {tier} tier, grounded in retrieved policies {cited}; "
            "no case to verify and no tools executed."
        )
    if audit.outcome == "executed" and audit.plan is not None:
        plan = audit.plan
        shape = (
            f"a contingency plan branching on {plan.contingency.branch_on}"
            if plan.contingency is not None and plan.contingency.branch_on
            else f"{len(plan.steps)} tool calls in {len(plan.stages)} parallel stage(s)"
        )
        remediated = (
            [r.requirement for r in audit.compliance.requirements if not r.satisfied]
            if audit.compliance is not None
            else []
        )
        checks = (
            f"Unmet obligation(s) {', '.join(remediated)} were turned into plan goals and "
            "discharged by the plan"
            if remediated
            else "All obligations and SLA constraints verified"
        )
        return (
            f"{checks}; executed {shape}, every linearization checked against the STRIPS model. "
            f"Extraction ran on tier {tier}."
        )
    if audit.outcome == "executed":
        return f"Verified with no tools requested; extraction ran on tier {tier}."
    return f"Outcome: {audit.outcome}. See the explanation log for details."


def compare(orchestrator: NeuroSymbolicOrchestrator, query: str) -> CompareResponse:
    """Run the orchestrator and the baseline on ``query`` and assemble the comparison."""
    start = time.perf_counter()
    audit = orchestrator.run(query)
    overhead_ms = (time.perf_counter() - start) * 1000.0
    saved: float | None = None
    if audit.cost is not None and audit.cost.frontier_only_llm_usd > 0:
        saved = round(100.0 * (1.0 - audit.cost.llm_usd / audit.cost.frontier_only_llm_usd), 1)
    snippets = _policy_snippets()
    return CompareResponse(
        audit=audit,
        baseline=evaluate_baseline(query, audit),
        orchestrator_summary=summarize_audit(audit),
        overhead_ms=round(overhead_ms, 2),
        llm_cost_saved_pct=saved,
        retrieval_snippets={h.doc_id: snippets.get(h.doc_id, "") for h in audit.retrieval},
        tokenization_preview=tokenization_preview(query),
        corpus_summary=corpus_summary(),
    )
