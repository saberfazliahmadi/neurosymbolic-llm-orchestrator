"""Pydantic v2 contracts shared by the pipeline, the API and the benchmark.

Internal algorithms use lightweight frozen dataclasses for speed; everything that
crosses a trust boundary (LLM output, HTTP payloads, audit logs) is validated
against the models in this module.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AllenSymbol = Literal["<", ">", "m", "mi", "o", "oi", "s", "si", "d", "di", "f", "fi", "="]
Language = Literal["de", "en"]
Tier = Literal["small_local", "mid_tier", "frontier_reasoning"]
Outcome = Literal["executed", "escalated_to_human", "rejected", "failed"]

_IDENT = re.compile(r"^[a-z][a-z0-9_]*$")


class StrictModel(BaseModel):
    """Base model: forbid unknown fields so malformed LLM JSON fails loudly."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- extraction


class Fact(StrictModel):
    """A ground first-order atom such as ``carries(sh_1042, pharma_cold)``."""

    predicate: str
    args: list[str] = Field(min_length=1, max_length=6)

    @field_validator("predicate")
    @classmethod
    def _predicate_is_identifier(cls, value: str) -> str:
        if not _IDENT.match(value):
            raise ValueError(f"predicate must be a lower-case identifier, got {value!r}")
        return value

    @field_validator("args")
    @classmethod
    def _args_are_constants(cls, value: list[str]) -> list[str]:
        for arg in value:
            if not _IDENT.match(arg):
                raise ValueError(f"argument must be a lower-case constant, got {arg!r}")
        return value

    def to_clause(self) -> str:
        """Render as Prolog-style text accepted by :mod:`orchestrator.logic.horn_engine`."""
        return f"{self.predicate}({', '.join(self.args)})"


class TemporalInterval(StrictModel):
    """A concrete time interval in hours relative to the scenario's day 0, 00:00."""

    name: str
    start: float
    end: float

    @model_validator(mode="after")
    def _non_empty(self) -> TemporalInterval:
        if self.end <= self.start:
            raise ValueError(f"interval {self.name!r} must satisfy start < end")
        return self


class TemporalConstraint(StrictModel):
    """A qualitative constraint ``source {relations} target`` (disjunction of Allen relations)."""

    source: str
    target: str
    relations: list[AllenSymbol] = Field(min_length=1)
    label: str = ""


class ComplexityFeatures(StrictModel):
    """Query features consumed by the cost-quality router."""

    token_length: int = Field(ge=0)
    logical_depth: int = Field(ge=0)
    temporal_constraints: int = Field(ge=0)
    compound_density: float = Field(ge=0.0, le=1.0)


class ExtractionResult(StrictModel):
    """Structured semantic frame the LLM must return (validated before use)."""

    entity: str
    language: Language
    intent: Literal["case", "question"] = "case"
    facts: list[Fact] = Field(default_factory=list)
    intervals: list[TemporalInterval] = Field(default_factory=list)
    constraints: list[TemporalConstraint] = Field(default_factory=list)
    goal_task: str | None = None
    unknown_fluents: list[str] = Field(default_factory=list)
    mentioned_tools: list[str] = Field(default_factory=list)
    complexity: ComplexityFeatures


# --------------------------------------------------------------------------- reasoning


class ProofNode(StrictModel):
    """XAI proof tree node: a proven atom, the rule that fired and its premises."""

    goal: str
    rule: str
    substitution: dict[str, str] = Field(default_factory=dict)
    children: list[ProofNode] = Field(default_factory=list)


class RequirementCheck(StrictModel):
    """One derived obligation and whether the knowledge base can prove it is met."""

    requirement: str
    satisfied: bool
    required_because: ProofNode
    satisfied_because: ProofNode | None = None


class ComplianceReport(StrictModel):
    """Closed-world compliance verdict over all derived obligations of an entity."""

    entity: str
    compliant: bool
    requirements: list[RequirementCheck]
    derived_fact_count: int


class TemporalConflict(StrictModel):
    """Explanation of an inconsistent interval network."""

    source: str
    target: str
    contributing_constraints: list[str]
    message: str


class TemporalReport(StrictModel):
    """Result of Allen path-consistency (plus optional exhaustive refinement search)."""

    consistent: bool
    network: dict[str, list[AllenSymbol]]
    conflict: TemporalConflict | None = None
    propagation_steps: int = 0


class PlanStep(StrictModel):
    """One primitive tool call in the final plan."""

    step_id: int
    action: str
    stage: int
    cost_usd: float
    latency_s: float


class CausalLink(StrictModel):
    """Producer step protects ``condition`` for consumer step."""

    producer: int
    condition: str
    consumer: int


class ConditionalPlan(StrictModel):
    """AND-OR contingency plan: run ``steps`` then branch on an observed fluent."""

    steps: list[str] = Field(default_factory=list)
    branch_on: str | None = None
    if_true: ConditionalPlan | None = None
    if_false: ConditionalPlan | None = None


class PlanReport(StrictModel):
    """Synthesised, verified, parallelisable tool plan."""

    goal: list[str]
    htn_task: str | None
    htn_sequence: list[str]
    htn_cost: float | None
    optimized_cost: float
    steps: list[PlanStep]
    orderings: list[tuple[int, int]]
    causal_links: list[CausalLink]
    stages: list[list[str]]
    total_cost_usd: float
    critical_path_latency_s: float
    all_linearizations_valid: bool
    contingency: ConditionalPlan | None = None


# --------------------------------------------------------------------------- routing / audit


class RoutingDecision(StrictModel):
    """Selected LLM tier with policy diagnostics."""

    tier: Tier
    policy: str
    action_values: dict[str, float]
    estimated_cost_usd: float


class RetrievalHit(StrictModel):
    """A fused retrieval result."""

    doc_id: str
    title: str
    score: float
    sparse_rank: int | None
    dense_rank: int | None


class CostBreakdown(StrictModel):
    """Simulated spend for one orchestration run."""

    llm_usd: float
    tools_usd: float
    total_usd: float
    tokens_in: int
    tokens_out: int
    frontier_only_llm_usd: float


class NodeTrace(StrictModel):
    """One behavior-tree tick record."""

    node: str
    status: str
    duration_ms: float


class ToolExecution(StrictModel):
    """Record of a simulated tool call."""

    action: str
    status: Literal["ok", "failed", "recovered", "skipped"]
    detail: str = ""


class AuditTrace(StrictModel):
    """Complete, replayable XAI report for one orchestration (a decision log, not a compliance certificate)."""

    request_id: str = Field(default_factory=lambda: uuid4().hex)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    query: str
    language: Language
    outcome: Outcome
    explanation: list[str]
    retrieval: list[RetrievalHit]
    routing: RoutingDecision | None = None
    extraction: ExtractionResult | None = None
    compliance: ComplianceReport | None = None
    temporal: TemporalReport | None = None
    plan: PlanReport | None = None
    execution: list[ToolExecution] = Field(default_factory=list)
    behavior_tree: list[NodeTrace] = Field(default_factory=list)
    cost: CostBreakdown | None = None


# --------------------------------------------------------------------------- API requests


class OrchestrationRequest(StrictModel):
    """Free-text DE/EN business request."""

    query: str = Field(min_length=5, max_length=8000)


class LogicRequest(StrictModel):
    """Ad-hoc Horn KB query: extra facts and rules on top of the DACH rule base."""

    facts: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    query: str
    use_domain_rules: bool = True


class TemporalRequest(StrictModel):
    """Interval network to check for consistency."""

    intervals: list[TemporalInterval] = Field(default_factory=list)
    constraints: list[TemporalConstraint] = Field(default_factory=list)


class PlanRequest(StrictModel):
    """Planning request over the built-in logistics tool domain."""

    task: str = Field(description="HTN task, e.g. ResolveCustomsHold or SettleInvoiceDispute")
    entity: str = "sh_1"
    unknown_fluents: list[str] = Field(default_factory=list)


class CorpusStatsRequest(StrictModel):
    """Optional texts; defaults to the bundled policy corpus."""

    texts: list[str] = Field(default_factory=list)
    phrase: tuple[str, str] | None = None
