"""Curated demo scenarios and the pure-LLM vs. neuro-symbolic comparison.

Everything the embedded console shows is computed here, in Python: the browser
only calls HTTP endpoints and renders the typed payloads below. The baseline is
the offline pure-LLM simulation from :func:`simulate_pure_llm`; every failure
reported against it is established by a symbolic check (Horn proof, Allen
path-consistency or STRIPS execution in every possible world), never asserted.
"""

from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

from orchestrator.behavior_tree.orchestrator_bt import (
    NeuroSymbolicOrchestrator,
    worlds_from_extraction,
)
from orchestrator.core.llm_client import simulate_pure_llm
from orchestrator.core.schemas import (
    AuditTrace,
    ExtractionResult,
    Language,
    Outcome,
    ProofNode,
    RequirementCheck,
    Tier,
)
from orchestrator.logic.horn_engine import build_dach_kb
from orchestrator.planning.htn_planner import LOGISTICS_TASKS
from orchestrator.planning.strips import GroundAction, ground_logistics
from orchestrator.retrieval.corpus_stats import CorpusAnalyzer
from orchestrator.retrieval.hybrid_index import load_policy_corpus
from orchestrator.retrieval.tokenizer import BilingualTokenizer, decompound
from orchestrator.routing.mdp_router import call_cost

# --------------------------------------------------------------------------- models


MutationGroup = Literal["compliance", "temporal", "observability", "privacy", "language"]


class DemoMutation(BaseModel):
    """A one-click "what-if" edit of a scenario's request text.

    The console applies it as a literal ``find`` -> ``replace`` substitution on the
    request and re-runs the comparison, so the verdict change is computed by the
    backend, never scripted in the browser. ``expected_outcome`` documents (and the
    test suite asserts) what the orchestrator decides on the mutated request.
    """

    id: str
    label: str
    group: MutationGroup
    description: str
    find: str = Field(min_length=1)
    replace: str = Field(min_length=1)
    expected_outcome: Outcome
    switch_label: str = Field(
        default="", description="Short label for the console's toggle switch."
    )
    switch_short: str = Field(
        default="", description="Two-word form of ``switch_label`` for run-history chips."
    )
    default_on: bool = Field(
        default=False,
        description="Switch position in the scenario's original request. A switch that starts "
        "ON is turned OFF by applying the mutation, one that starts OFF is turned ON by it.",
    )


InspectorTab = Literal["logic", "temporal", "plan", "retrieval", "trace"]


class DemoScenario(BaseModel):
    """One curated, one-click scenario for the console."""

    id: str
    title: str
    subtitle: str
    category: Literal["compliance", "temporal", "planning", "ordering", "contingency", "retrieval"]
    language: Language
    query: str
    skills_highlighted: list[str]
    mutations: list[DemoMutation] = Field(default_factory=list)
    short_title: str = Field(default="", description="Plain-English title for the scenario picker.")
    icon: str = Field(default="", description="One emoji for the scenario picker.")
    plain_tag: str = Field(default="", description="One- or two-word plain-English theme.")
    plain_summary: str = Field(default="", description="One jargon-free sentence about the case.")
    focus_tab: InspectorTab = Field(
        default="logic", description="Inspector tab that best shows this scenario."
    )


FailureKind = Literal["compliance", "temporal", "ordering", "contingency", "grounding", "audit"]


class BaselineFailure(BaseModel):
    """A concrete defect of the pure-LLM answer, found by a symbolic verifier."""

    kind: FailureKind
    title: str
    detail: str
    plain: str = Field(default="", description="The same defect in one jargon-free sentence.")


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


StageKey = Literal["retrieval", "routing", "parsing", "verification", "planning", "execution"]
StageStatus = Literal["success", "blocked", "escalated", "skipped"]


class PipelineStage(BaseModel):
    """One of the six pipeline stages, summarised from the behavior-tree trace."""

    key: StageKey
    label: str
    status: StageStatus
    duration_ms: float
    detail: str = Field(description="One-sentence narration of what this stage did on this run.")
    plain_label: str = Field(default="", description="Plain-English stage name.")
    plain_detail: str = Field(default="", description="The narration without jargon.")


HighlightKind = Literal["route", "goods", "carrier", "doc", "status", "time", "data", "question"]


class CaseHighlight(BaseModel):
    """One glanceable fact of the case, derived from the live extraction."""

    kind: HighlightKind
    text: str
    ok: bool | None = Field(default=None, description="True/False colours a status chip.")
    technical: str = Field(default="", description="The extracted fact(s) behind the chip.")


class ObligationNote(BaseModel):
    """A derived obligation explained in plain English for the console."""

    requirement: str
    satisfied: bool
    title: str
    why: str = Field(description="Why the rule base requires it, from the proof's ground facts.")
    status: str = Field(description="Whether and how the request provides it.")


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
    pipeline: list[PipelineStage] = Field(default_factory=list)
    obligations: list[ObligationNote] = Field(default_factory=list)
    orchestrator_plain: str = Field(
        default="",
        description="What the orchestrator caught or did, in one or two plain sentences.",
    )
    case_highlights: list[CaseHighlight] = Field(
        default_factory=list,
        description="Glanceable facts of the request, recomputed from every extraction.",
    )


# --------------------------------------------------------------------------- scenarios

DEMO_SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        id="de-cold-chain-hitl",
        short_title="Missing Customs",
        icon="🛂",
        plain_tag="Compliance",
        plain_summary="Vaccines from Hamburg to Zürich, but the customs declaration and temperature log are missing.",
        focus_tab="logic",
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
        mutations=[
            DemoMutation(
                id="attach-evidence",
                switch_label="Customs form & temp log",
                switch_short="Customs form",
                default_on=False,
                label="Attach temperature log + customs declaration",
                group="compliance",
                description="Turn the modal obligation into supplied evidence: both missing "
                "obligations become provable, so the case may execute.",
                find="Ein lückenloses Temperaturprotokoll muss für die gesamte Strecke "
                "vorgelegt werden.",
                replace="Ein lückenloses Temperaturprotokoll liegt für die gesamte Strecke vor; "
                "die Zollanmeldung liegt vor.",
                expected_outcome="executed",
            ),
            DemoMutation(
                id="non-gdp-carrier",
                switch_label="Pharma-approved carrier",
                switch_short="Pharma carrier",
                default_on=True,
                label="Switch to a non-GDP carrier",
                group="compliance",
                description="Negate the carrier certification: the gdp_carrier obligation fails too.",
                find="ist GDP-zertifiziert.",
                replace="ist nicht GDP-zertifiziert.",
                expected_outcome="escalated_to_human",
            ),
        ],
    ),
    DemoScenario(
        id="de-temporal-sla-conflict",
        short_title="Time Conflict",
        icon="⏰",
        plain_tag="Time Conflict",
        plain_summary="The customs inspection, unloading and dock-slot times cannot all fit together.",
        focus_tab="temporal",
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
        mutations=[
            DemoMutation(
                id="shift-inspection",
                switch_label="Inspection at 07:00 (before dock slot)",
                switch_short="Inspection 07:00",
                default_on=False,
                label="Move customs inspection to 07:00–08:30",
                group="temporal",
                description="Finish the inspection before the dock slot opens: the Allen "
                "network becomes path-consistent.",
                find="von 10:00 bis 12:00",
                replace="von 07:00 bis 08:30",
                expected_outcome="executed",
            ),
        ],
    ),
    DemoScenario(
        id="de-parallel-reroute",
        short_title="Parallel Reroute",
        icon="⚡",
        plain_tag="Smart Plan",
        plain_summary="A valid cold-chain reroute where independent steps can run at the same time.",
        focus_tab="plan",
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
        mutations=[
            DemoMutation(
                id="non-gdp-carrier",
                switch_label="Pharma-approved carrier",
                switch_short="Pharma carrier",
                default_on=True,
                label="Switch to a non-GDP carrier",
                group="compliance",
                description="Negate the certification: gdp_carrier cannot be remediated by a tool.",
                find="ist GDP-zertifiziert und",
                replace="ist nicht GDP-zertifiziert und",
                expected_outcome="escalated_to_human",
            ),
            DemoMutation(
                id="modal-certification",
                switch_label="Certification confirmed",
                switch_short="Certification",
                default_on=True,
                label='Turn the fact into a modal ("muss … sein")',
                group="compliance",
                description="A requirement is not evidence: the parser no longer asserts the "
                "certification, so the obligation is unproven.",
                find="ist GDP-zertifiziert und",
                replace="muss GDP-zertifiziert sein und",
                expected_outcome="escalated_to_human",
            ),
            DemoMutation(
                id="missing-customs",
                switch_label="Customs declaration on file",
                switch_short="Customs papers",
                default_on=True,
                label="Remove the customs declaration",
                group="compliance",
                description="The missing declaration is remediable: the planner adds "
                "FileCustomsClearance as a goal instead of stopping.",
                find="die Zollanmeldung liegt vor",
                replace="die Zollanmeldung fehlt",
                expected_outcome="executed",
            ),
            DemoMutation(
                id="customs-unknown",
                switch_label="Customs status unknown",
                switch_short="Customs unknown",
                default_on=False,
                label="Make the customs status unknown",
                group="observability",
                description="Partial observability: the linear POP plan becomes an AND-OR "
                "contingency tree that senses first.",
                find="Bitte versenden, sobald",
                replace="Der Zollstatus ist unbekannt. Bitte versenden, sobald",
                expected_outcome="executed",
            ),
        ],
    ),
    DemoScenario(
        id="en-interacting-subgoals",
        short_title="Wrong Tool Order",
        icon="🔀",
        plain_tag="Safety Order",
        plain_summary="Customs release, invoice fix and credit note only work in one safe order.",
        focus_tab="plan",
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
        mutations=[
            DemoMutation(
                id="us-hosting",
                switch_label="Consignee data hosted in the US",
                switch_short="US data",
                default_on=False,
                label="Host consignee data in Virginia (US)",
                group="privacy",
                description="Personal data outside the EU triggers the eu_data_residency obligation.",
                find="release the customs hold.",
                replace="release the customs hold. Consignee personal data is hosted in Virginia.",
                expected_outcome="escalated_to_human",
            ),
            DemoMutation(
                id="add-vaccines",
                switch_label="Vaccines on board",
                switch_short="Vaccines",
                default_on=False,
                label="Load vaccines on this shipment",
                group="compliance",
                description="Pharma cargo derives GDP-carrier and temperature-log obligations "
                "that nothing in the request satisfies.",
                find="Shipment SH-7002 from",
                replace="Shipment SH-7002 with vaccines from",
                expected_outcome="escalated_to_human",
            ),
        ],
    ),
    DemoScenario(
        id="en-contingency-customs",
        short_title="Unknown Hold",
        icon="❓",
        plain_tag="Check & Branch",
        plain_summary="Nobody knows whether customs is holding the shipment: check first, then branch.",
        focus_tab="plan",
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
        mutations=[
            DemoMutation(
                id="customs-known",
                switch_label="Customs hold confirmed",
                switch_short="Customs hold",
                default_on=False,
                label="Resolve uncertainty: a customs hold exists",
                group="observability",
                description="With the hold observed there is one world, so the contingency tree "
                "collapses into a plain POP schedule.",
                find="it is unknown whether a customs hold exists",
                replace="there is a customs hold",
                expected_outcome="executed",
            ),
        ],
    ),
    DemoScenario(
        id="de-compound-policy-routing",
        short_title="Policy Q&A",
        icon="🔍",
        plain_tag="Search & Cost",
        plain_summary="A German policy question full of long compound words, answered with a cheaper model.",
        focus_tab="retrieval",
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
        mutations=[
            DemoMutation(
                id="ask-in-english",
                switch_label="Ask in English",
                switch_short="English",
                default_on=False,
                label="Ask the same question in English",
                group="language",
                description="Same policies, no compounds to split: compare compound density "
                "and retrieval ranks across languages.",
                find="Welche Pflichten nennt der Kühlkettenüberwachungsvertrag für die "
                "Temperaturaufzeichnung während der Gefahrgutbeförderung, und welche "
                "Zollabfertigungsfrist gilt bei Exporten in die Schweiz?",
                replace="Which duties does the cold-chain monitoring agreement set for "
                "temperature recording during dangerous-goods transport, and which customs "
                "clearance deadline applies to exports to Switzerland?",
                expected_outcome="executed",
            ),
        ],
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


_ATOM = re.compile(r"^(\w+)\((.*)\)$")
_CITY = {
    "mailand": "Milan",
    "zuerich": "Zürich",
    "muenchen": "München",
    "koeln": "Köln",
    "duesseldorf": "Düsseldorf",
    "nuernberg": "Nürnberg",
}
OBLIGATION_TITLE = {
    "customs_declaration": "Customs declaration",
    "temperature_log": "Temperature log",
    "gdp_carrier": "Pharma-approved carrier (GDP)",
    "adr_carrier": "Dangerous-goods (ADR) carrier",
    "dual_approval": "Second approval",
    "eu_data_residency": "EU data hosting",
    "export_license": "Export license",
}
_GOODS = {
    "pharma_cold": "cold-chain pharmaceuticals",
    "pharma": "pharmaceuticals",
    "dual_use": "dual-use goods",
}
_TIER_PLAIN = {
    "small_local": "small local",
    "mid_tier": "mid-size",
    "frontier_reasoning": "frontier",
}


def humanize(token: str) -> str:
    """``carrier_reserved(sh_1)`` -> ``carrier reserved``; ``DispatchShipment(x)`` -> ``dispatch shipment``."""
    name = token.split("(", 1)[0]
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_", " ")
    return name.strip().lower()


def _place(token: str) -> str:
    return _CITY.get(token, token.replace("_", " ").title())


def _atoms(node: ProofNode) -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    stack = [node]
    while stack:
        current = stack.pop()
        match = _ATOM.match(current.goal.replace(" ", ""))
        if match:
            out.append((match.group(1), match.group(2).split(",")))
        stack.extend(current.children)
    return out


def _explain_obligation(check: RequirementCheck) -> ObligationNote:
    atoms = _atoms(check.required_because)
    first = dict(reversed(atoms))
    goods = sorted({args[1] for pred, args in atoms if pred == "carries" and len(args) == 2})
    goods_text = " and ".join(_GOODS.get(g, humanize(g)) for g in goods) or "these goods"
    req = check.requirement
    if req == "customs_declaration":
        origin = first.get("origin_city", ["", ""])[-1]
        dest = first.get("destination_city", ["", ""])[-1]
        eu = {args[0] for pred, args in atoms if pred == "eu_member"}
        country = {
            args[0]: args[1] for pred, args in atoms if pred == "located_in" and len(args) == 2
        }

        def zone(city: str) -> str:
            if city not in country:
                return ""
            return " (EU)" if country[city] in eu else " (non-EU)"

        why = (
            f"The shipment goes from {_place(origin)}{zone(origin)} to {_place(dest)}{zone(dest)}, "
            "which crosses a customs border."
            if origin and dest
            else "The route crosses a customs border."
        )
    elif req == "temperature_log":
        why = f"It carries {goods_text}, which must stay within a set temperature range."
    elif req == "gdp_carrier":
        why = f"It carries {goods_text}, so the carrier must be certified for Good Distribution Practice."
    elif req == "adr_carrier":
        why = f"It carries {goods_text}, which are dangerous goods under ADR."
    elif req == "dual_approval":
        why = "The shipment is high-value, so a second person must approve it."
    elif req == "eu_data_residency":
        why = "It processes consignee personal data, which must be hosted inside the EU."
    elif req == "export_license":
        why = "It carries dual-use goods across a customs border."
    else:
        why = f"A policy rule ({check.required_because.rule}) requires it."
    title = OBLIGATION_TITLE.get(req, humanize(req).capitalize())
    status = (
        "Provided: the request contains the evidence."
        if check.satisfied
        else f"Missing: nothing in the request proves the {title.lower()}."
    )
    return ObligationNote(
        requirement=req, satisfied=check.satisfied, title=title, why=why, status=status
    )


_GOODS_CHIP = {
    "pharma_cold": "Vaccines (keep at 2–8 °C)",
    "hazardous": "Hazardous goods",
    "dual_use": "Dual-use goods",
}
_DOC_CHIP = {"customs_declaration": "Customs declaration", "temperature_log": "Temperature log"}


def _carrier(token: str) -> str:
    """``examplecarrier_north`` -> ``ExampleCarrier-North``."""
    head, _, tail = token.partition("_")
    name = "ExampleCarrier" if head == "examplecarrier" else head.title()
    return f"{name}-{tail.title()}" if tail else name


def _clock(hour: float) -> str:
    h = int(hour) % 24
    m = round((hour - int(hour)) * 60)
    return f"{h:02d}:{m:02d}"


def _fact(predicate: str, *args: str) -> str:
    return f"{predicate}({', '.join(args)})"


def case_highlights(audit: AuditTrace) -> list[CaseHighlight]:
    """Glanceable chips for the console's case card, from the extracted frame.

    ``text`` is everyday English for the Simple View; ``technical`` names the
    extracted fact(s) the chip was derived from, shown as a tooltip.
    """
    frame = audit.extraction
    if frame is None:
        return []
    out: list[CaseHighlight] = []
    facts: dict[str, list[list[str]]] = {}
    for f in frame.facts:
        facts.setdefault(f.predicate, []).append(list(f.args))
    if frame.intent == "question":
        lang = "German" if frame.language == "de" else "English"
        out.append(
            CaseHighlight(
                kind="question",
                text=f"Policy question in {lang}",
                technical=f"intent=question, language={frame.language}",
            )
        )
    origin = facts.get("origin_city", [[""]])[0]
    dest = facts.get("destination_city", [[""]])[0]
    if origin[-1] and dest[-1]:
        out.append(
            CaseHighlight(
                kind="route",
                text=f"{_place(origin[-1])} → {_place(dest[-1])}",
                technical=f"{_fact('origin_city', *origin)}, {_fact('destination_city', *dest)}",
            )
        )
    for args in facts.get("carries", []):
        out.append(
            CaseHighlight(
                kind="goods",
                text=_GOODS_CHIP.get(args[1], humanize(args[1]).capitalize()),
                technical=_fact("carries", *args),
            )
        )
    certified = {args[0] for args in facts.get("certified", []) if args[1] == "gdp"}
    for args in facts.get("booked_with", []):
        ok = args[1] in certified
        out.append(
            CaseHighlight(
                kind="carrier", text=_carrier(args[1]), technical=_fact("booked_with", *args)
            )
        )
        out.append(
            CaseHighlight(
                kind="status",
                text="Pharma-approved carrier (GDP)" if ok else "Not pharma-approved (no GDP)",
                ok=ok,
                technical=_fact("certified", args[1], "gdp")
                if ok
                else f"no certified({args[1]}, gdp)",
            )
        )
    for args in facts.get("has_doc", []):
        out.append(
            CaseHighlight(
                kind="doc",
                text=_DOC_CHIP.get(args[1], humanize(args[1]).capitalize()),
                ok=True,
                technical=_fact("has_doc", *args),
            )
        )
    for args in facts.get("on_customs_hold", []):
        out.append(
            CaseHighlight(
                kind="status",
                text="On customs hold",
                ok=False,
                technical=_fact("on_customs_hold", *args),
            )
        )
    if "customs_hold" in frame.unknown_fluents:
        out.append(
            CaseHighlight(
                kind="status",
                text="Customs hold unknown",
                ok=None,
                technical="unknown fluent: customs_hold",
            )
        )
    for args in facts.get("data_hosted_in", []):
        eu = args[1] in {"eu", "de", "at", "ch", "fr", "nl"}
        out.append(
            CaseHighlight(
                kind="data",
                text=f"Data hosted in {args[1].upper()}",
                ok=eu,
                technical=_fact("data_hosted_in", *args),
            )
        )
    for iv in frame.intervals:
        out.append(
            CaseHighlight(
                kind="time",
                text=f"{humanize(iv.name).capitalize()} {_clock(iv.start)}–{_clock(iv.end)}",
                technical=f"interval {iv.name} = [{iv.start:g}, {iv.end:g}] h",
            )
        )
    return out


def obligation_notes(audit: AuditTrace) -> list[ObligationNote]:
    """Plain-English explanation of every derived obligation."""
    if audit.compliance is None:
        return []
    return [_explain_obligation(r) for r in audit.compliance.requirements]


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
        plain = ""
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
                needs = ", ".join(humanize(m) for m in missing) or ", ".join(
                    f"no {humanize(b)}" for b in blocked
                )
                plain = f"Tried to {humanize(action.name)} before {needs}"
                break
            state = action.apply(state)
        if problem is None and not goal <= state:
            problem = f"Chain ends without reaching goal {', '.join(sorted(goal - state))}"
            plain = "Its tool chain never reaches the goal: " + ", ".join(
                humanize(g) for g in sorted(goal - state)
            )
        if problem is not None and problem not in seen:
            seen.add(problem)
            title = (
                "Commits to one linear plan under uncertainty"
                if kind == "contingency"
                else "Tool-ordering precondition violated"
            )
            if kind == "contingency":
                unknown = " and ".join(humanize(f) for f in frame.unknown_fluents)
                plain = f"Assumed one fixed plan although the {unknown} is unknown. {plain}"
            failures.append(
                BaselineFailure(
                    kind=kind,
                    title=title,
                    detail=f"In {_world_label(world, frame)}: {problem}.",
                    plain=f"{plain}.",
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
                        plain=f"Missed the required {OBLIGATION_TITLE.get(req.requirement, humanize(req.requirement)).lower()}.",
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
                    plain="Rejected the case although every requirement is met.",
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
                    kind="temporal",
                    title="Missed transitive SLA conflict",
                    detail=detail,
                    plain=(
                        f"Missed that the {humanize(conflict.source)} and {humanize(conflict.target)} "
                        "times contradict each other."
                        if conflict
                        else "Missed that the time windows contradict each other."
                    ),
                )
            )
        elif not answer.temporal_consistent and audit.temporal.consistent:
            failures.append(
                BaselineFailure(
                    kind="temporal",
                    title="False temporal alarm",
                    plain="Flagged a schedule conflict that does not exist.",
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
                plain="Answered from memory without citing any company policy.",
                detail=f"No policy is retrieved or cited; the orchestrator grounds its answer in {cited}.",
            )
        )
    failures.append(
        BaselineFailure(
            kind="audit",
            title="No machine-checkable proof",
            plain="Gives no proof an auditor could check.",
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


def plain_outcome(audit: AuditTrace) -> str:
    """What the orchestrator caught or did, in one or two jargon-free sentences."""
    unmet = (
        [r.requirement for r in audit.compliance.requirements if not r.satisfied]
        if audit.compliance is not None
        else []
    )
    titles = ", ".join(OBLIGATION_TITLE.get(r, humanize(r)).lower() for r in unmet)
    if audit.outcome == "escalated_to_human":
        if audit.temporal is not None and not audit.temporal.consistent:
            conflict = audit.temporal.conflict
            pair = (
                f"the {humanize(conflict.source)} and {humanize(conflict.target)} times"
                if conflict
                else "the time windows"
            )
            return (
                f"Proved that {pair} cannot all be met, so nothing ran. "
                "A human reviewer gets the exact conflict."
            )
        if unmet:
            n = len(unmet)
            return (
                f"Caught {n} missing requirement{'s' if n > 1 else ''} ({titles}) and stopped "
                "before any tool ran. A human reviewer gets the full proof."
            )
        return "A safety check failed, so nothing ran and a human reviewer took over."
    if audit.extraction is not None and audit.extraction.intent == "question":
        ids = ", ".join(h.doc_id for h in audit.retrieval)
        return f"Answered with {len(audit.retrieval)} cited company policies ({ids}) on a cheaper model."
    plan = audit.plan
    if audit.outcome == "executed" and plan is not None:
        if plan.contingency is not None and plan.contingency.branch_on:
            return (
                f"Checks the {humanize(plan.contingency.branch_on)} first, then takes the safe "
                "branch either way. Every possible path is verified before anything runs."
            )
        parallel = sum(len(s) for s in plan.stages if len(s) > 1)
        how = f", {parallel} of them in parallel" if parallel else ""
        if unmet:
            return (
                f"Added the missing {titles} as plan steps, then ran {len(plan.steps)} tools "
                f"in a verified order{how}."
            )
        return f"All checks passed. Ran {len(plan.steps)} tools in a verified order{how}."
    if audit.outcome == "executed":
        return "All checks passed; no tools were needed."
    return f"Outcome: {audit.outcome.replace('_', ' ')}."


_STAGE_PLAIN = {
    "retrieval": "Search policies",
    "routing": "Pick model",
    "parsing": "Read text",
    "verification": "Check rules & time",
    "planning": "Plan steps",
    "execution": "Act or escalate",
}


def _plain_stage_detail(stage: PipelineStage, audit: AuditTrace) -> str:
    frame = audit.extraction
    key, status = stage.key, stage.status
    if key == "retrieval":
        n = len(audit.retrieval)
        return f"Found {n} relevant company policies." if n else "No matching policies found."
    if key == "routing":
        tier = audit.routing.tier if audit.routing else ""
        return f"Chose the {_TIER_PLAIN.get(tier, tier)} model: cheaper than always using the biggest one."
    if key == "parsing":
        if frame is None or status != "success":
            return "Could not turn the text into structured facts."
        bits = [f"{len(frame.facts)} facts"] if frame.facts else []
        if frame.intervals:
            bits.append(f"{len(frame.intervals)} time windows")
        return "The LLM turned the text into " + (" and ".join(bits) or "a structured frame") + "."
    if key == "verification":
        if status == "skipped":
            return "This is a question, not a shipment: nothing to verify."
        if status == "success":
            return "Every rule and time window checks out."
        if audit.temporal is not None and not audit.temporal.consistent:
            return "Stopped: the time windows contradict each other."
        unmet = [
            OBLIGATION_TITLE.get(r.requirement, humanize(r.requirement)).lower()
            for r in (audit.compliance.requirements if audit.compliance else [])
            if not r.satisfied
        ]
        return "Stopped: missing " + (", ".join(unmet) or "a required check") + "."
    if key == "planning":
        plan = audit.plan
        if plan is None:
            return (
                "Skipped: nothing safe to plan."
                if status != "skipped" or audit.outcome == "escalated_to_human"
                else "No tools requested, nothing to plan."
            )
        if plan.contingency is not None and plan.contingency.branch_on:
            return "Planned a check-first route: inspect, then take the right branch."
        parallel = sum(len(s) for s in plan.stages if len(s) > 1)
        extra = f"; {parallel} can run at the same time" if parallel else ""
        return f"Planned {len(plan.steps)} tool calls in a safe order{extra}."
    if status == "escalated":
        return "Sent to a human reviewer with the proof. No tools ran."
    if audit.execution:
        return f"Ran {len(audit.execution)} tools in the verified order and confirmed the goal was reached."
    if frame is not None and frame.intent == "question":
        return "Answered from the retrieved policies."
    return "Nothing to run."


def with_plain_labels(stages: list[PipelineStage], audit: AuditTrace) -> list[PipelineStage]:
    """Attach the plain-English stage names and narration used by the console."""
    return [
        s.model_copy(
            update={
                "plain_label": _STAGE_PLAIN[s.key],
                "plain_detail": _plain_stage_detail(s, audit),
            }
        )
        for s in stages
    ]


# --------------------------------------------------------------------------- pipeline stages


def _node_index(audit: AuditTrace) -> dict[str, tuple[str, float]]:
    """Map ``Type:name`` and bare ``name`` of every ticked node to ``(status, duration_ms)``."""
    index: dict[str, tuple[str, float]] = {}
    for node in audit.behavior_tree:
        value = (node.status, node.duration_ms)
        index[node.node] = value
        index.setdefault(node.node.split(":", 1)[-1], value)
    return index


def pipeline_stages(audit: AuditTrace) -> list[PipelineStage]:
    """Summarise the behavior-tree trace as the six stages the console visualises.

    Statuses are read from the node ticks of this run, durations are the measured
    ``duration_ms`` of the node that implements the stage.
    """
    nodes = _node_index(audit)
    frame = audit.extraction
    is_question = frame is not None and frame.intent == "question"
    escalated = audit.outcome == "escalated_to_human"

    def tick(name: str) -> tuple[str | None, float]:
        status, duration = nodes.get(name, (None, 0.0))
        return status, round(duration, 3)

    stages: list[PipelineStage] = []

    _, ms = tick("retrieve_policies")
    ids = ", ".join(h.doc_id for h in audit.retrieval) or "no policies"
    stages.append(
        PipelineStage(
            key="retrieval",
            label="Hybrid IR",
            status="success" if audit.retrieval else "skipped",
            duration_ms=ms,
            detail=f"BM25 + dense retrieval fused by RRF returned {ids}.",
        )
    )

    _, ms = tick("route_llm_tier")
    tier = audit.routing.tier if audit.routing else "n/a"
    stages.append(
        PipelineStage(
            key="routing",
            label="RL Router",
            status="success" if audit.routing else "skipped",
            duration_ms=ms,
            detail=f"The learned policy routed extraction to the {tier} tier "
            "from four complexity features.",
        )
    )

    status, ms = tick("extract_with_escalation")
    parsed = (
        f"{len(frame.facts)} facts, {len(frame.intervals)} intervals, "
        f"{len(frame.constraints)} SLA constraints, goal {frame.goal_task or 'none'}"
        if frame
        else "nothing"
    )
    stages.append(
        PipelineStage(
            key="parsing",
            label="LLM Parser",
            status="success" if frame is not None and status == "SUCCESS" else "blocked",
            duration_ms=ms,
            detail=f"Schema-validated extraction: {parsed}.",
        )
    )

    status, ms = tick("Sequence:verified")
    if is_question or status is None:
        verify = PipelineStage(
            key="verification",
            label="Symbolic Verifier",
            status="skipped",
            duration_ms=ms,
            detail="Policy question: no case facts to verify.",
        )
    elif status == "SUCCESS":
        verify = PipelineStage(
            key="verification",
            label="Symbolic Verifier",
            status="success",
            duration_ms=ms,
            detail="Horn obligations and Allen SLA network verified (or remediable).",
        )
    else:
        reasons: list[str] = []
        if audit.compliance is not None:
            unmet = [r.requirement for r in audit.compliance.requirements if not r.satisfied]
            if unmet:
                reasons.append("unproven " + ", ".join(unmet))
        if audit.temporal is not None and not audit.temporal.consistent:
            reasons.append("an empty Allen relation (SLA contradiction)")
        verify = PipelineStage(
            key="verification",
            label="Symbolic Verifier",
            status="blocked",
            duration_ms=ms,
            detail="Blocked: " + (" and ".join(reasons) or "a failed check") + ".",
        )
    stages.append(verify)

    status, ms = tick("synthesize_plan")
    plan = audit.plan
    if plan is not None:
        shape = (
            f"an AND-OR contingency tree branching on {plan.contingency.branch_on}"
            if plan.contingency is not None and plan.contingency.branch_on
            else f"{len(plan.steps)} steps in {len(plan.stages)} parallel POP stages"
        )
        planning = PipelineStage(
            key="planning",
            label="HTN / POP / A*",
            status="success",
            duration_ms=ms,
            detail=f"HTN decomposition, A* cost optimum and POP produced {shape}.",
        )
    else:
        planning = PipelineStage(
            key="planning",
            label="HTN / POP / A*",
            status="escalated" if status == "FAILURE" else "skipped",
            duration_ms=ms,
            detail="Skipped: the case never reached planning."
            if escalated or is_question
            else "No tool calls requested, nothing to plan.",
        )
    stages.append(planning)

    hitl = next((n for n in audit.behavior_tree if n.node.startswith("HITLEscalation:")), None)
    _, guard_ms = tick("Guard:plan_verified")
    if escalated:
        execution = PipelineStage(
            key="execution",
            label="Behavior Tree / HITL",
            status="escalated",
            duration_ms=round(hitl.duration_ms, 3) if hitl else 0.0,
            detail="Escalated to a human reviewer with the proof attached; 0 tools ran.",
        )
    elif audit.execution:
        ok = sum(1 for e in audit.execution if e.status in {"ok", "recovered"})
        execution = PipelineStage(
            key="execution",
            label="Behavior Tree / HITL",
            status="success",
            duration_ms=guard_ms,
            detail=f"Guarded execution ran {ok}/{len(audit.execution)} tool calls; "
            "goal state re-checked.",
        )
    else:
        execution = PipelineStage(
            key="execution",
            label="Behavior Tree / HITL",
            status="success" if audit.outcome == "executed" else "skipped",
            duration_ms=guard_ms,
            detail="Answered from retrieved policies; no tools executed."
            if is_question
            else "Nothing to execute.",
        )
    stages.append(execution)
    return stages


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
        pipeline=with_plain_labels(pipeline_stages(audit), audit),
        obligations=obligation_notes(audit),
        orchestrator_plain=plain_outcome(audit),
        case_highlights=case_highlights(audit),
    )
