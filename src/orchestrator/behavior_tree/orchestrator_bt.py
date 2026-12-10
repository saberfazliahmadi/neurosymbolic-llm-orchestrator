"""End-to-end neuro-symbolic orchestration as a behavior tree.

::

    Sequence orchestrate
    |- Action  retrieve_policies            HybridIndex (BM25 + dense, RRF)
    |- Action  route_llm_tier               MDPRouter / PPO policy
    |- Retry   extract_with_escalation      LLM -> Pydantic-validated frame (tier escalates on retry)
    |- Selector verify_or_escalate
    |  |- Action answer_policy_question     (questions without a shipment case)
    |  |- Sequence verified
    |  |  |- Action    verify_compliance    Horn KB, closed-world obligations, proof trees
    |  |  |- Action    verify_temporal      Allen path consistency (+ exhaustive search)
    |  |  |- Condition compliant_or_remediable
    |  |  `- Condition temporally_consistent
    |  `- Sequence explain_and_escalate
    |     |- Action explain_violation
    |     `- HITLEscalation compliance_officer          (RUNNING: nothing executes)
    |- Selector plan_or_escalate
    |  |- Condition no_actions_requested
    |  |- Action    synthesize_plan          HTN -> A* -> POP (+ belief-state contingency)
    |  `- HITLEscalation planning_failed
    `- Selector execute_or_escalate
       |- Guard plan_verified -> Action execute_with_guards   precondition guard + recovery
       `- HITLEscalation execution_failed
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import ValidationError

from orchestrator.behavior_tree.nodes import (
    Action,
    Condition,
    Guard,
    HITLEscalation,
    Node,
    Retry,
    Selector,
    Status,
)
from orchestrator.behavior_tree.nodes import Sequence as SequenceNode
from orchestrator.core.config import OrchestratorSettings
from orchestrator.core.llm_client import (
    DeterministicLLMClient,
    ExtractionError,
    LLMClient,
    SemanticExtractor,
    detect_language,
)
from orchestrator.core.schemas import (
    AuditTrace,
    CausalLink,
    ComplexityFeatures,
    ComplianceReport,
    ConditionalPlan,
    CostBreakdown,
    ExtractionResult,
    NodeTrace,
    Outcome,
    PlanReport,
    PlanStep,
    RetrievalHit,
    RoutingDecision,
    TemporalReport,
    ToolExecution,
)
from orchestrator.logic.allen_temporal import check_temporal_consistency
from orchestrator.logic.horn_engine import KnowledgeBase, build_dach_kb, check_compliance
from orchestrator.planning.htn_planner import (
    LOGISTICS_METHODS,
    LOGISTICS_TASKS,
    HTNError,
    HTNPlanner,
)
from orchestrator.planning.pop_planner import (
    PlanningError,
    POPResult,
    plan_from_actions,
    verify_all_linearizations,
)
from orchestrator.planning.strips import (
    GroundAction,
    PlanningProblem,
    State,
    default_initial_state,
    eligible_carriers,
    ground_logistics,
)
from orchestrator.retrieval.hybrid_index import (
    TUNED_RETRIEVAL_CONFIG,
    HybridIndex,
    load_policy_corpus,
)
from orchestrator.routing.mdp_router import call_cost, pretrained_router
from orchestrator.search.astar_planner import (
    AStarPlanner,
    BeliefStateContingencySolver,
    SearchError,
)


class Router(Protocol):
    """Anything that maps query features to an LLM tier."""

    def select(self, features: ComplexityFeatures, attempt: int = 0) -> RoutingDecision:
        """Choose a tier."""
        ...


# Unmet obligations that the requested workflow itself can fix (goal atoms to add).
REMEDIABLE: dict[str, str] = {"customs_declaration": "customs_cleared({e})"}
CERT_FOR_REQUIREMENT: dict[str, str] = {"gdp_carrier": "gdp", "adr_carrier": "adr"}


# =========================================================================== world model


def worlds_from_flags(
    entity: str,
    *,
    customs_hold: bool,
    customs_required: bool,
    docs_present: bool,
    firmware_outdated: bool,
    unknown: Sequence[str] = (),
) -> list[State]:
    """Possible initial states. The first world is the pessimistic one (unknowns true)."""
    base = set(default_initial_state(entity))
    if customs_hold:
        base.add(f"customs_hold({entity})")
    elif not customs_required:
        base.add(f"customs_cleared({entity})")
    if docs_present:
        base.add(f"customs_docs({entity})")
    if firmware_outdated:
        base.add(f"firmware_outdated({entity})")
    worlds: list[set[str]] = [base]
    if "customs_hold" in unknown:
        worlds = [w | {f"customs_hold({entity})"} for w in worlds] + [
            (w - {f"customs_hold({entity})"}) | {f"customs_cleared({entity})"} for w in worlds
        ]
    if "firmware_outdated" in unknown:
        worlds = [w | {f"firmware_outdated({entity})"} for w in worlds] + [
            w - {f"firmware_outdated({entity})"} for w in worlds
        ]
    return [frozenset(w) for w in worlds]


def worlds_from_extraction(frame: ExtractionResult, kb: KnowledgeBase) -> list[State]:
    """Derive possible initial states from extracted facts plus KB obligations."""
    e = frame.entity
    present = {(f.predicate, tuple(f.args)) for f in frame.facts}
    customs_required = kb.prove(f"requires({e}, customs_declaration)") is not None
    return worlds_from_flags(
        e,
        customs_hold=("on_customs_hold", (e,)) in present,
        customs_required=customs_required,
        docs_present=("has_doc", (e, "customs_declaration")) in present,
        firmware_outdated=("firmware_outdated", (e,)) in present,
        unknown=frame.unknown_fluents,
    )


# =========================================================================== planning


class PlanSynthesisError(RuntimeError):
    """No verified plan could be produced."""


@dataclass
class SynthesizedPlan:
    """Report plus executable artefacts."""

    report: PlanReport
    linear: list[GroundAction]
    actions: tuple[GroundAction, ...]
    pop: POPResult


@dataclass
class PlanSynthesizer:
    """HTN (process conformance) -> A* (cost-optimal bindings) -> POP (parallel, threat-free)."""

    latency_weight: float = 0.02
    max_nodes: int = 20_000

    def synthesize(
        self,
        entity: str,
        task: str,
        worlds: Sequence[State],
        extra_goals: frozenset[str] = frozenset(),
        required_certifications: Sequence[str] = (),
    ) -> SynthesizedPlan:
        """Produce a verified plan for ``task`` (contingent if several worlds are possible)."""
        carriers = eligible_carriers(required_certifications)
        if not carriers:
            raise PlanSynthesisError(f"no backup carrier holds {sorted(required_certifications)}")
        actions = ground_logistics(entity, carriers)
        htn = HTNPlanner(
            LOGISTICS_TASKS, LOGISTICS_METHODS, actions, latency_weight=self.latency_weight
        )
        goal = htn.goal_of(task, entity) | extra_goals
        init = worlds[0]
        try:
            htn_result = htn.decompose(task, entity, init)
            htn_seq = [a.name for a in htn_result.plan]
            htn_cost: float | None = round(
                sum(a.weighted_cost(self.latency_weight) for a in htn_result.plan), 4
            )
        except HTNError:
            htn_seq, htn_cost = [], None
        try:
            optimal = AStarPlanner(self.latency_weight).search(PlanningProblem(init, goal, actions))
            pop = plan_from_actions(init, goal, optimal.plan, self.max_nodes)
        except (SearchError, PlanningError) as exc:
            raise PlanSynthesisError(str(exc)) from exc
        contingency: ConditionalPlan | None = None
        if len(worlds) > 1:
            try:
                contingency = BeliefStateContingencySolver(self.latency_weight).solve(
                    worlds, goal, actions
                )
            except SearchError as exc:
                raise PlanSynthesisError(f"contingency planning failed: {exc}") from exc
        stage_ids = pop.stage_ids()
        stage_of = {sid: i for i, batch in enumerate(stage_ids) for sid in batch}
        real = pop.action_steps()
        steps = [
            PlanStep(
                step_id=sid,
                action=real[sid].name,
                stage=stage_of[sid],
                cost_usd=real[sid].cost_usd,
                latency_s=real[sid].latency_s,
            )
            for batch in stage_ids
            for sid in batch
        ]
        report = PlanReport(
            goal=sorted(goal),
            htn_task=task,
            htn_sequence=htn_seq,
            htn_cost=htn_cost,
            optimized_cost=round(optimal.cost, 4),
            steps=steps,
            orderings=sorted((a, b) for a, b in pop.orderings if a in real and b in real),
            causal_links=sorted(
                (
                    CausalLink(
                        producer=lk.producer, condition=str(lk.literal), consumer=lk.consumer
                    )
                    for lk in pop.links
                ),
                key=lambda c: (c.producer, c.consumer, c.condition),
            ),
            stages=pop.stages(),
            total_cost_usd=round(sum(s.cost_usd for s in steps), 4),
            critical_path_latency_s=sum(
                max(real[sid].latency_s for sid in batch) for batch in stage_ids
            ),
            all_linearizations_valid=verify_all_linearizations(pop, init, goal),
            contingency=contingency,
        )
        return SynthesizedPlan(report, pop.linearization(), actions, pop)


# =========================================================================== tools


ToolHandler = Callable[[GroundAction], bool]


@dataclass
class ToolRegistry:
    """Maps action schema names to (simulated or real) tool implementations."""

    handlers: dict[str, ToolHandler] = field(default_factory=dict)
    observe: Callable[[str, State], bool] = field(default=lambda fluent, state: fluent in state)

    def call(self, action: GroundAction) -> bool:
        """Invoke the tool for ``action`` (default: simulated success)."""
        handler = self.handlers.get(action.name.split("(", 1)[0])
        return True if handler is None else handler(action)


# =========================================================================== blackboard


@dataclass
class Blackboard:
    """Shared state of one orchestration run."""

    query: str
    trace: list[NodeTrace] = field(default_factory=list)
    retrieval: list[RetrievalHit] = field(default_factory=list)
    context: list[str] = field(default_factory=list)
    features: ComplexityFeatures | None = None
    routing: RoutingDecision | None = None
    attempt: int = 0
    extraction: ExtractionResult | None = None
    extraction_error: str | None = None
    kb: KnowledgeBase | None = None
    compliance: ComplianceReport | None = None
    remediation_goals: set[str] = field(default_factory=set)
    temporal: TemporalReport | None = None
    worlds: list[State] = field(default_factory=list)
    plan: SynthesizedPlan | None = None
    execution: list[ToolExecution] = field(default_factory=list)
    explanation: list[str] = field(default_factory=list)
    escalation: str | None = None
    llm_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    tools_usd: float = 0.0


# =========================================================================== orchestrator


class NeuroSymbolicOrchestrator:
    """Builds and runs the orchestration behavior tree."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        index: HybridIndex | None = None,
        router: Router | None = None,
        settings: OrchestratorSettings | None = None,
        tools: ToolRegistry | None = None,
        router_kind: Literal["q_learning", "ppo"] = "q_learning",
    ) -> None:
        self.settings = settings or OrchestratorSettings()
        self.llm: LLMClient = llm or DeterministicLLMClient()
        if index is None:
            docs, _ = load_policy_corpus()
            index = HybridIndex(docs, TUNED_RETRIEVAL_CONFIG)
        self.index = index
        self._doc_text = {d.doc_id: d.text for d in index.documents}
        if router is None:
            if router_kind == "ppo":
                from orchestrator.routing.ppo_policy import PPOTrainer

                trainer = PPOTrainer()
                trainer.train()
                router = trainer
            else:
                router = pretrained_router()
        self.router: Router = router
        self.tools = tools or ToolRegistry()
        self.featurizer = SemanticExtractor()
        self.synthesizer = PlanSynthesizer(
            latency_weight=self.settings.latency_weight_usd_per_s,
            max_nodes=self.settings.planner_max_nodes,
        )
        self.tree = self._build_tree()

    # ------------------------------------------------------------------ public
    def run(self, query: str) -> AuditTrace:
        """Orchestrate one request and return its audit trace."""
        bb = Blackboard(query=query)
        status = self.tree.tick(bb)
        outcome: Outcome
        if status is Status.SUCCESS:
            outcome = "executed"
        elif status is Status.RUNNING:
            outcome = "escalated_to_human"
        else:
            outcome = "rejected" if bb.extraction is None else "failed"
        frontier_usd, _, _ = call_cost(
            "frontier_reasoning", bb.features.token_length if bb.features else 0
        )
        return AuditTrace(
            query=query,
            language=bb.extraction.language if bb.extraction else detect_language(query),
            outcome=outcome,
            explanation=bb.explanation,
            retrieval=bb.retrieval,
            routing=bb.routing,
            extraction=bb.extraction,
            compliance=bb.compliance,
            temporal=bb.temporal,
            plan=bb.plan.report if bb.plan else None,
            execution=bb.execution,
            behavior_tree=bb.trace,
            cost=CostBreakdown(
                llm_usd=round(bb.llm_usd, 6),
                tools_usd=round(bb.tools_usd, 4),
                total_usd=round(bb.llm_usd + bb.tools_usd, 6),
                tokens_in=bb.tokens_in,
                tokens_out=bb.tokens_out,
                frontier_only_llm_usd=round(frontier_usd, 6),
            ),
        )

    # ------------------------------------------------------------------ tree
    def _build_tree(self) -> Node[Blackboard]:
        retries = 1 + self.settings.max_extraction_retries
        return SequenceNode(
            "orchestrate",
            [
                Action("retrieve_policies", self._retrieve),
                Action("route_llm_tier", self._route),
                Retry(
                    "extract_with_escalation",
                    Action("extract_semantic_frame", self._extract),
                    retries,
                    on_retry=self._escalate_tier,
                ),
                Selector(
                    "verify_or_escalate",
                    [
                        Action("answer_policy_question", self._answer_question),
                        SequenceNode(
                            "verified",
                            [
                                Action("verify_compliance", self._verify_compliance),
                                Action("verify_temporal", self._verify_temporal),
                                Condition("compliant_or_remediable", self._compliant_or_remediable),
                                Condition(
                                    "temporally_consistent",
                                    lambda bb: bb.temporal is not None and bb.temporal.consistent,
                                ),
                            ],
                        ),
                        SequenceNode(
                            "explain_and_escalate",
                            [
                                Action("explain_violation", self._explain_violation),
                                HITLEscalation(
                                    "compliance_officer",
                                    self._violation_reason,
                                    self._record_escalation,
                                ),
                            ],
                        ),
                    ],
                ),
                Selector(
                    "plan_or_escalate",
                    [
                        Condition(
                            "no_actions_requested",
                            lambda bb: (
                                bb.extraction is not None and bb.extraction.goal_task is None
                            ),
                        ),
                        Action("synthesize_plan", self._plan),
                        HITLEscalation(
                            "planning_failed",
                            lambda bb: "no verified plan",
                            self._record_escalation,
                        ),
                    ],
                ),
                Selector(
                    "execute_or_escalate",
                    [
                        Condition("nothing_to_execute", lambda bb: bb.plan is None),
                        Guard(
                            "plan_verified",
                            lambda bb: (
                                bb.plan is not None and bb.plan.report.all_linearizations_valid
                            ),
                            Action("execute_with_guards", self._execute),
                        ),
                        HITLEscalation(
                            "execution_failed",
                            lambda bb: "tool execution failed",
                            self._record_escalation,
                        ),
                    ],
                ),
            ],
        )

    # ------------------------------------------------------------------ leaves
    def _retrieve(self, bb: Blackboard) -> Status:
        hits = self.index.search(bb.query, top_k=self.settings.retrieval_top_k)
        bb.retrieval = [
            RetrievalHit(
                doc_id=h.doc_id,
                title=h.title,
                score=round(h.score, 6),
                sparse_rank=h.sparse_rank,
                dense_rank=h.dense_rank,
            )
            for h in hits
        ]
        bb.context = [self._doc_text[h.doc_id] for h in hits]
        bb.explanation.append(
            "Retrieved policies: " + ", ".join(f"{h.doc_id} ({h.title})" for h in hits)
        )
        return Status.SUCCESS

    def _route(self, bb: Blackboard) -> Status:
        bb.features = self.featurizer.extract(bb.query).complexity
        bb.routing = self.router.select(bb.features, attempt=0)
        bb.explanation.append(
            f"Routed to {bb.routing.tier} via {bb.routing.policy} (features: {bb.features.model_dump()})"
        )
        return Status.SUCCESS

    def _escalate_tier(self, bb: Blackboard, attempt: int) -> None:
        assert bb.features is not None
        bb.attempt = attempt
        bb.routing = self.router.select(bb.features, attempt=attempt)
        bb.explanation.append(f"Extraction retry {attempt}: escalated to {bb.routing.tier}")

    def _extract(self, bb: Blackboard) -> Status:
        assert bb.routing is not None
        assert bb.features is not None
        usd, t_in, t_out = call_cost(bb.routing.tier, bb.features.token_length)
        bb.llm_usd += usd
        bb.tokens_in += t_in
        bb.tokens_out += t_out
        try:
            bb.extraction = self.llm.extract(bb.query, tier=bb.routing.tier, context=bb.context)
        except (ExtractionError, ValidationError) as exc:
            bb.extraction_error = str(exc)
            return Status.FAILURE
        bb.explanation.append(
            f"Extracted {len(bb.extraction.facts)} facts, {len(bb.extraction.intervals)} intervals, "
            f"{len(bb.extraction.constraints)} temporal constraints, goal={bb.extraction.goal_task}"
        )
        return Status.SUCCESS

    def _answer_question(self, bb: Blackboard) -> Status:
        """Policy questions (no shipment case) are answered from sources, not verified as cases."""
        assert bb.extraction is not None
        if bb.extraction.intent != "question":
            return Status.FAILURE
        sources = ", ".join(h.doc_id for h in bb.retrieval)
        bb.explanation.append(
            f"Policy question: answer grounded in retrieved sources [{sources}]; no case to verify."
        )
        return Status.SUCCESS

    def _verify_compliance(self, bb: Blackboard) -> Status:
        assert bb.extraction is not None
        kb = build_dach_kb()
        for f in bb.extraction.facts:
            kb.tell(f.to_clause())
        bb.kb = kb
        bb.compliance = check_compliance(kb, bb.extraction.entity)
        for req in bb.compliance.requirements:
            verdict = "satisfied" if req.satisfied else "NOT satisfied"
            bb.explanation.append(
                f"Obligation {req.requirement}: {verdict} (rule {req.required_because.rule})"
            )
        return Status.SUCCESS

    def _compliant_or_remediable(self, bb: Blackboard) -> bool:
        assert bb.compliance is not None
        assert bb.extraction is not None
        unmet = [r.requirement for r in bb.compliance.requirements if not r.satisfied]
        if not unmet:
            return True
        if bb.extraction.goal_task is None or any(r not in REMEDIABLE for r in unmet):
            return False
        bb.remediation_goals = {REMEDIABLE[r].format(e=bb.extraction.entity) for r in unmet}
        bb.explanation.append(
            f"Unmet obligations {unmet} are remediable by plan goals {sorted(bb.remediation_goals)}"
        )
        return True

    def _verify_temporal(self, bb: Blackboard) -> Status:
        assert bb.extraction is not None
        bb.temporal = check_temporal_consistency(bb.extraction.intervals, bb.extraction.constraints)
        if bb.extraction.intervals or bb.extraction.constraints:
            bb.explanation.append(
                "Temporal network consistent"
                if bb.temporal.consistent
                else f"Temporal contradiction: {bb.temporal.conflict.message if bb.temporal.conflict else ''}"
            )
        return Status.SUCCESS

    def _explain_violation(self, bb: Blackboard) -> Status:
        if bb.compliance is not None:
            for r in bb.compliance.requirements:
                if not r.satisfied:
                    bb.explanation.append(
                        f"VIOLATION: '{r.requirement}' is required (proof: {r.required_because.goal} via "
                        f"{r.required_because.rule}) but no satisfying evidence is provable."
                    )
        if bb.temporal is not None and bb.temporal.conflict is not None:
            bb.explanation.append(f"VIOLATION: {bb.temporal.conflict.message}")
        return Status.SUCCESS

    def _violation_reason(self, bb: Blackboard) -> str:
        unmet = (
            [r.requirement for r in bb.compliance.requirements if not r.satisfied]
            if bb.compliance
            else []
        )
        temporal = bb.temporal is not None and not bb.temporal.consistent
        return f"compliance violations={unmet} temporal_conflict={temporal}"

    @staticmethod
    def _record_escalation(bb: Blackboard, reason: str) -> None:
        bb.escalation = reason
        bb.explanation.append(f"Escalated to human reviewer: {reason}")

    def _plan(self, bb: Blackboard) -> Status:
        assert bb.extraction is not None
        assert bb.kb is not None
        assert bb.compliance is not None
        frame = bb.extraction
        assert frame.goal_task is not None
        bb.worlds = worlds_from_extraction(frame, bb.kb)
        certs = sorted(
            {
                CERT_FOR_REQUIREMENT[r.requirement]
                for r in bb.compliance.requirements
                if r.requirement in CERT_FOR_REQUIREMENT
            }
        )
        try:
            bb.plan = self.synthesizer.synthesize(
                frame.entity, frame.goal_task, bb.worlds, frozenset(bb.remediation_goals), certs
            )
        except (PlanSynthesisError, HTNError) as exc:
            bb.explanation.append(f"Planning failed: {exc}")
            return Status.FAILURE
        r = bb.plan.report
        bb.explanation.append(
            f"Plan for {r.htn_task}: {len(r.steps)} steps in {len(r.stages)} parallel stages, "
            f"weighted cost {r.optimized_cost:.2f} (HTN reference {r.htn_cost}); stages={r.stages}"
        )
        if r.contingency is not None:
            bb.explanation.append(f"Contingency plan branches on {r.contingency.branch_on}")
        return Status.SUCCESS

    def _execute(self, bb: Blackboard) -> Status:
        assert bb.plan is not None
        assert bb.worlds
        state = bb.worlds[0]
        goal = frozenset(bb.plan.report.goal)
        by_name = {a.name: a for a in bb.plan.actions}
        if bb.plan.report.contingency is not None:
            node: ConditionalPlan | None = bb.plan.report.contingency
            sequence: list[GroundAction] = []
            while node is not None:
                for name in node.steps:
                    ok, state = self._run_tool(bb, by_name[name], state)
                    if not ok:
                        return Status.FAILURE
                    sequence.append(by_name[name])
                if node.branch_on is None:
                    break
                observed = self.tools.observe(node.branch_on, state)
                bb.explanation.append(f"Observed {node.branch_on} = {observed}")
                node = node.if_true if observed else node.if_false
        else:
            for action in bb.plan.linear:
                ok, state = self._run_tool(bb, action, state)
                if not ok:
                    return Status.FAILURE
        if not goal <= state:
            bb.explanation.append(f"Goal not reached; missing {sorted(goal - state)}")
            return Status.FAILURE
        bb.explanation.append("All tool calls executed; goal state verified.")
        return Status.SUCCESS

    def _run_tool(self, bb: Blackboard, action: GroundAction, state: State) -> tuple[bool, State]:
        if not action.applicable(state):
            bb.execution.append(
                ToolExecution(action=action.name, status="skipped", detail="precondition guard")
            )
            return False, state
        if self.tools.call(action):
            bb.execution.append(ToolExecution(action=action.name, status="ok"))
            bb.tools_usd += action.cost_usd
            return True, action.apply(state)
        # Fallback recovery: same schema, different binding (e.g. another backup carrier).
        assert bb.plan is not None
        schema = action.name.split("(", 1)[0]
        alternatives = (
            a for a in bb.plan.actions if a.name.startswith(schema + "(") and a.name != action.name
        )
        for alt in itertools.islice(alternatives, 3):
            if alt.applicable(state) and self.tools.call(alt):
                bb.execution.append(
                    ToolExecution(
                        action=alt.name, status="recovered", detail=f"fallback for {action.name}"
                    )
                )
                bb.tools_usd += alt.cost_usd
                return True, alt.apply(state)
        bb.execution.append(
            ToolExecution(action=action.name, status="failed", detail="no fallback succeeded")
        )
        return False, state


def timed_run(orchestrator: NeuroSymbolicOrchestrator, query: str) -> tuple[AuditTrace, float]:
    """Run and measure wall-clock milliseconds."""
    started = time.perf_counter()
    trace = orchestrator.run(query)
    return trace, (time.perf_counter() - started) * 1000
