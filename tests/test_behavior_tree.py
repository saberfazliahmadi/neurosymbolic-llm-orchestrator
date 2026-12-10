"""Behavior-tree semantics, semantic extraction and end-to-end orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from orchestrator.behavior_tree.nodes import (
    Action,
    Condition,
    Guard,
    HITLEscalation,
    Retry,
    Selector,
    Status,
)
from orchestrator.behavior_tree.nodes import Sequence as SequenceNode
from orchestrator.behavior_tree.orchestrator_bt import (
    NeuroSymbolicOrchestrator,
    PlanSynthesisError,
    PlanSynthesizer,
    ToolRegistry,
    timed_run,
    worlds_from_flags,
)
from orchestrator.core.llm_client import (
    DeterministicLLMClient,
    ExtractionError,
    SemanticExtractor,
    detect_language,
    simulate_pure_llm,
)
from orchestrator.core.schemas import ExtractionResult, NodeTrace, Tier
from orchestrator.planning.strips import GroundAction

# --------------------------------------------------------------------------- node semantics


@dataclass
class BB:
    trace: list[NodeTrace] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    counter: int = 0


def _leaf(name: str, status: Status) -> Action[BB]:
    def fn(bb: BB) -> Status:
        bb.log.append(name)
        return status

    return Action(name, fn)


def test_sequence_stops_at_first_non_success() -> None:
    bb = BB()
    tree: SequenceNode[BB] = SequenceNode(
        "s", [_leaf("a", Status.SUCCESS), _leaf("b", Status.RUNNING), _leaf("c", Status.SUCCESS)]
    )
    assert tree.tick(bb) is Status.RUNNING
    assert bb.log == ["a", "b"]
    assert bb.trace[-1].node == "Sequence:s"


def test_selector_returns_first_non_failure() -> None:
    bb = BB()
    tree: Selector[BB] = Selector(
        "f", [_leaf("a", Status.FAILURE), _leaf("b", Status.SUCCESS), _leaf("c", Status.SUCCESS)]
    )
    assert tree.tick(bb) is Status.SUCCESS
    assert bb.log == ["a", "b"]
    assert Selector[BB]("empty", []).tick(BB()) is Status.FAILURE


def test_guard_blocks_child_when_predicate_false() -> None:
    bb = BB()
    assert (
        Guard[BB]("g", lambda _: False, _leaf("unsafe", Status.SUCCESS)).tick(bb) is Status.FAILURE
    )
    assert bb.log == []
    assert Guard[BB]("g", lambda _: True, _leaf("safe", Status.SUCCESS)).tick(bb) is Status.SUCCESS


def test_retry_calls_hook_and_stops_on_success() -> None:
    bb = BB()

    def flaky(b: BB) -> Status:
        b.counter += 1
        return Status.SUCCESS if b.counter == 3 else Status.FAILURE

    hooks: list[int] = []
    node = Retry[BB]("r", Action("flaky", flaky), 5, on_retry=lambda _b, i: hooks.append(i))
    assert node.tick(bb) is Status.SUCCESS
    assert bb.counter == 3
    assert hooks == [1, 2]
    assert Retry[BB]("r2", _leaf("x", Status.FAILURE), 2).tick(BB()) is Status.FAILURE
    with pytest.raises(ValueError, match="max_attempts"):
        Retry[BB]("bad", _leaf("x", Status.FAILURE), 0)


def test_hitl_escalation_halts_parent_sequence() -> None:
    bb = BB()
    reasons: list[str] = []
    tree: SequenceNode[BB] = SequenceNode(
        "s",
        [
            HITLEscalation("human", lambda _: "needs review", lambda _b, r: reasons.append(r)),
            _leaf("dispatch", Status.SUCCESS),
        ],
    )
    assert tree.tick(bb) is Status.RUNNING
    assert reasons == ["needs review"]
    assert "dispatch" not in bb.log
    assert Condition[BB]("c", lambda b: b.counter == 0).tick(bb) is Status.SUCCESS


# --------------------------------------------------------------------------- extraction


def test_language_detection() -> None:
    assert detect_language("Die Sendung muss umgeleitet werden und der Zoll ist offen.") == "de"
    assert (
        detect_language("The shipment must be rerouted and the customs check is pending.") == "en"
    )


def test_extractor_reads_negation_modal_and_pending_correctly() -> None:
    text = (
        "Sendung SH-4100 mit Impfstoffen von Hamburg nach Zürich. Spediteur ExampleCarrier-North ist nicht "
        "GDP-zertifiziert. Eine Zollanmeldung muss beigefügt werden."
    )
    frame = SemanticExtractor().extract(text)
    preds = {(f.predicate, tuple(f.args)) for f in frame.facts}
    assert frame.entity == "sh_4100"
    assert ("carries", ("sh_4100", "pharma_cold")) in preds
    assert not any(p == "certified" for p, _ in preds)
    assert not any(p == "has_doc" for p, _ in preds)


def test_extractor_temporal_and_unknown_fluents() -> None:
    text = (
        "Sendung SH-4200: Der Zollstatus ist unbekannt. Die Zollinspektion ist von 07:30 bis 09:00 "
        "angesetzt und darf sich nicht mit der Verladung überschneiden."
    )
    frame = SemanticExtractor().extract(text)
    assert "customs_hold" in frame.unknown_fluents
    assert frame.intervals[0].name == "customs_inspection"
    assert frame.constraints[0].relations == ["<", ">", "m", "mi"]


def test_baseline_misses_multi_hop_and_trusts_modal_phrasing() -> None:
    text = (
        "Shipment SH-4300 with vaccines travels from Hamburg to Zurich. Carrier ExampleCarrier-North must be "
        "GDP-certified."
    )
    base = simulate_pure_llm(text, SemanticExtractor())
    assert base.compliant is True  # modal phrasing read as fact
    frame = SemanticExtractor().extract(text)
    assert frame.language == "en"


def test_deterministic_client_reports_tier_costs() -> None:
    client = DeterministicLLMClient()
    small = client.complete("Sendung SH-1 von Hamburg nach Wien.", tier="small_local")
    frontier = client.complete("Sendung SH-1 von Hamburg nach Wien.", tier="frontier_reasoning")
    assert small.cost_usd < frontier.cost_usd
    assert ExtractionResult.model_validate_json(small.text).entity == "sh_1"


# --------------------------------------------------------------------------- orchestration


@pytest.fixture(scope="module")
def orch() -> NeuroSymbolicOrchestrator:
    return NeuroSymbolicOrchestrator()


REROUTE = (
    "Sendung SH-9001 mit Impfstoffen von Hamburg nach Zürich muss umgeleitet werden. Spediteur "
    "ExampleCarrier-North ist GDP-zertifiziert und liefert Live-Telemetrie; die Zollanmeldung liegt vor. "
    "Sensor validieren, Ersatzspediteur buchen, Rampenslot sperren, Lager informieren und versenden."
)


def test_compliant_reroute_executes_with_parallel_stages(orch: NeuroSymbolicOrchestrator) -> None:
    trace, ms = timed_run(orch, REROUTE)
    assert trace.outcome == "executed", trace.explanation
    assert trace.plan is not None
    assert trace.plan.all_linearizations_valid
    assert len(trace.plan.stages) < len(trace.plan.steps)
    assert any(
        "examplecarrier_north" in s.action or "examplecarrier_alpine" in s.action
        for s in trace.plan.steps
    )
    assert all(e.status == "ok" for e in trace.execution)
    assert trace.cost is not None
    assert trace.cost.llm_usd <= trace.cost.frontier_only_llm_usd
    assert ms > 0


def test_violation_escalates_with_proof(orch: NeuroSymbolicOrchestrator) -> None:
    trace = orch.run(
        "Shipment SH-9002 with vaccines from Hamburg to Zurich must be rerouted. Carrier ExampleCarrier-Rhine is not "
        "GDP-certified. The customs declaration is attached."
    )
    assert trace.outcome == "escalated_to_human"
    assert trace.plan is None
    assert trace.execution == []
    assert trace.compliance is not None
    assert any(
        not r.satisfied and r.requirement == "gdp_carrier" for r in trace.compliance.requirements
    )
    assert any("VIOLATION" in e for e in trace.explanation)


def test_temporal_contradiction_escalates(orch: NeuroSymbolicOrchestrator) -> None:
    trace = orch.run(
        "Sendung SH-9003: Das Lieferfenster ist von 08:00 bis 12:00 und der Rampenslot von 11:00 bis 13:00. "
        "Der Rampenslot muss vollständig innerhalb des Lieferfensters liegen."
    )
    assert trace.outcome == "escalated_to_human"
    assert trace.temporal is not None
    assert trace.temporal.conflict is not None


def test_policy_question_is_answered_not_planned(orch: NeuroSymbolicOrchestrator) -> None:
    trace = orch.run("Welche Zollfrist gilt bei Exporten in die Schweiz?")
    assert trace.outcome == "executed"
    assert trace.plan is None
    assert trace.retrieval[0].doc_id == "P03"


def test_contingency_plan_is_executed_by_observation(orch: NeuroSymbolicOrchestrator) -> None:
    trace = orch.run(
        "Sendung SH-9004 von Hamburg nach Zürich muss umgeleitet werden. Der Zollstatus ist unbekannt, "
        "die Zollanmeldung liegt vor. Sensor validieren, Ersatzspediteur buchen, Rampenslot sperren und versenden."
    )
    assert trace.plan is not None
    assert trace.plan.contingency is not None
    assert trace.plan.contingency.branch_on == "customs_hold(sh_9004)"
    assert trace.outcome == "executed"
    assert any("Observed" in e for e in trace.explanation)


def test_tool_failure_recovers_with_alternative_binding() -> None:
    def reserve(action: GroundAction) -> bool:
        return "examplecarrier_north" not in action.name  # primary choice fails

    orch = NeuroSymbolicOrchestrator(tools=ToolRegistry(handlers={"ReserveBackupCarrier": reserve}))
    trace = orch.run(REROUTE)
    assert trace.outcome == "executed"
    assert any(e.status == "recovered" for e in trace.execution)


def test_unrecoverable_tool_failure_escalates() -> None:
    orch = NeuroSymbolicOrchestrator(
        tools=ToolRegistry(handlers={"LockDockSlot": lambda _a: False})
    )
    trace = orch.run(REROUTE)
    assert trace.outcome == "escalated_to_human"
    assert any(e.status == "failed" for e in trace.execution)


class _BrokenLLM:
    def __init__(self) -> None:
        self.tiers: list[Tier] = []

    def extract(self, query: str, *, tier: Tier, context: Sequence[str] = ()) -> ExtractionResult:
        self.tiers.append(tier)
        raise ExtractionError("malformed JSON")


def test_extraction_retries_escalate_then_reject() -> None:
    llm = _BrokenLLM()
    orch = NeuroSymbolicOrchestrator(llm=llm)  # type: ignore[arg-type]
    trace = orch.run(REROUTE)
    assert trace.outcome == "rejected"
    assert len(llm.tiers) == 3
    assert any("retry" in e for e in trace.explanation)


def test_plan_synthesizer_rejects_impossible_certification() -> None:
    worlds = worlds_from_flags(
        "sh_1",
        customs_hold=False,
        customs_required=False,
        docs_present=False,
        firmware_outdated=False,
    )
    with pytest.raises(PlanSynthesisError, match="no backup carrier"):
        PlanSynthesizer().synthesize(
            "sh_1", "SecureCapacity", worlds, required_certifications=["gdp", "iso_x"]
        )


def test_worlds_from_flags_enumerates_unknowns() -> None:
    worlds = worlds_from_flags(
        "sh_1",
        customs_hold=False,
        customs_required=True,
        docs_present=True,
        firmware_outdated=False,
        unknown=["customs_hold", "firmware_outdated"],
    )
    assert len(worlds) == 4
    assert "customs_hold(sh_1)" in worlds[0]
    assert "firmware_outdated(sh_1)" in worlds[0]
