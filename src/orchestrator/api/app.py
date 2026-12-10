"""FastAPI service exposing the orchestrator and each symbolic capability.

Run locally::

    uvicorn orchestrator.api.app:app --reload

The interactive console is served at ``/`` and the OpenAPI docs at ``/docs``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from orchestrator import __version__
from orchestrator.api.demo import DEMO_SCENARIOS, CompareResponse, DemoScenario, compare
from orchestrator.api.demo import corpus_summary as cached_corpus_summary
from orchestrator.behavior_tree.orchestrator_bt import (
    NeuroSymbolicOrchestrator,
    PlanSynthesisError,
    PlanSynthesizer,
    worlds_from_flags,
)
from orchestrator.core.config import get_llm_settings, get_orchestrator_settings
from orchestrator.core.llm_client import build_llm_client
from orchestrator.core.schemas import (
    AuditTrace,
    CorpusStatsRequest,
    LogicRequest,
    OrchestrationRequest,
    PlanReport,
    PlanRequest,
    ProofNode,
    TemporalReport,
    TemporalRequest,
)
from orchestrator.logic.allen_temporal import check_temporal_consistency
from orchestrator.logic.horn_engine import KnowledgeBase, build_dach_kb, parse_atom, unify
from orchestrator.planning.htn_planner import LOGISTICS_TASKS, HTNError
from orchestrator.retrieval.corpus_stats import CorpusAnalyzer
from orchestrator.retrieval.hybrid_index import load_policy_corpus


class HealthResponse(BaseModel):
    """Liveness payload."""

    status: str
    version: str
    llm_provider: str


class LogicAnswer(BaseModel):
    """One answer to a Horn query."""

    bindings: dict[str, str]
    proof: ProofNode


class LogicResponse(BaseModel):
    """Backward-chaining answers plus forward-chaining cross-check."""

    query: str
    proven: bool
    answers: list[LogicAnswer]
    forward_chaining_agrees: bool
    derived_fact_count: int


class CorpusStatsResponse(BaseModel):
    """Zipf / Heaps fits and optional phrase co-occurrence estimate."""

    total_tokens: int
    vocabulary_size: int
    zipf_exponent: float
    zipf_constant_c: float
    zipf_r_squared: float
    heaps_k: float
    heaps_beta: float
    heaps_r_squared: float
    cooccurrence: dict[str, Any] | None = None


@lru_cache(maxsize=1)
def get_orchestrator() -> NeuroSymbolicOrchestrator:
    """Process-wide orchestrator (index + pretrained router are built once)."""
    return NeuroSymbolicOrchestrator(
        llm=build_llm_client(get_llm_settings()), settings=get_orchestrator_settings()
    )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Warm up the orchestrator and corpus statistics so the first request is fast."""
    get_orchestrator()
    cached_corpus_summary()
    yield


app = FastAPI(
    title="Neuro-Symbolic LLM Orchestrator",
    version=__version__,
    description=(
        "DACH supply-chain & SLA compliance orchestration: LLM extraction verified by Horn logic and "
        "Allen interval algebra, planned with HTN/A*/POP, routed by RL, executed via a behavior tree."
    ),
    lifespan=lifespan,
)

OrchestratorDep = Annotated[NeuroSymbolicOrchestrator, Depends(get_orchestrator)]

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def console() -> FileResponse:
    """Embedded zero-build XAI console (pure HTML/CSS/JS, works offline)."""
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness probe."""
    return HealthResponse(
        status="ok", version=__version__, llm_provider=get_llm_settings().provider
    )


@app.post("/v1/orchestrate", response_model=AuditTrace, tags=["orchestration"])
def orchestrate(req: OrchestrationRequest, orch: OrchestratorDep) -> AuditTrace:
    """Run the full behavior tree on a DE/EN request and return the XAI audit trace."""
    return orch.run(req.query)


@app.post("/v1/verify-logic", response_model=LogicResponse, tags=["symbolic"])
def verify_logic(req: LogicRequest) -> LogicResponse:
    """TELL facts/rules, ASK a query; every answer carries a proof tree."""
    kb = build_dach_kb() if req.use_domain_rules else KnowledgeBase()
    try:
        for i, rule in enumerate(req.rules):
            kb.tell(rule, name=f"user_rule_{i}")
        kb.tell_many(req.facts)
        goal = parse_atom(req.query)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result = kb.ask(goal)
    derived = kb.forward_chain()
    fc_answers = {a for a in derived if unify(goal, a) is not None}
    bc_answers = {proof.atom for _, proof in result.answers}
    return LogicResponse(
        query=req.query,
        proven=result.proven,
        answers=[LogicAnswer(bindings=b, proof=p.to_model()) for b, p in result.answers],
        forward_chaining_agrees=fc_answers == bc_answers,
        derived_fact_count=len(derived),
    )


@app.post("/v1/verify-temporal", response_model=TemporalReport, tags=["symbolic"])
def verify_temporal(req: TemporalRequest) -> TemporalReport:
    """Allen path-consistency (plus exhaustive refinement) over intervals and SLA constraints."""
    return check_temporal_consistency(req.intervals, req.constraints)


@app.post("/v1/plan", response_model=PlanReport, tags=["planning"])
def plan(req: PlanRequest) -> PlanReport:
    """HTN -> A* -> POP plan for a built-in logistics task (contingent if fluents are unknown)."""
    if req.task not in LOGISTICS_TASKS:
        raise HTTPException(
            status_code=404, detail=f"unknown task; choose from {sorted(LOGISTICS_TASKS)}"
        )
    worlds = worlds_from_flags(
        req.entity,
        customs_hold=req.task in {"ResolveCustomsHold", "SettleInvoiceDispute"},
        customs_required=True,
        docs_present=False,
        firmware_outdated=req.task == "UpdateAndValidateSensor",
        unknown=req.unknown_fluents,
    )
    try:
        return (
            PlanSynthesizer(get_orchestrator_settings().latency_weight_usd_per_s)
            .synthesize(req.entity, req.task, worlds)
            .report
        )
    except (PlanSynthesisError, HTNError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/v1/corpus-stats", response_model=CorpusStatsResponse, tags=["retrieval"])
def corpus_stats(req: CorpusStatsRequest) -> CorpusStatsResponse:
    """Zipf and Heaps law fits (bundled policy corpus by default) and phrase co-occurrence."""
    texts = req.texts or [f"{d.title}. {d.text}" for d in load_policy_corpus()[0]]
    try:
        analyzer = CorpusAnalyzer(texts)
        co = analyzer.cooccurrence(*req.phrase).__dict__ if req.phrase else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    z = analyzer.zipf()
    h = analyzer.heaps()
    return CorpusStatsResponse(
        total_tokens=z.total_tokens,
        vocabulary_size=z.vocabulary_size,
        zipf_exponent=round(z.exponent, 4),
        zipf_constant_c=round(z.constant_c, 4),
        zipf_r_squared=round(z.r_squared, 4),
        heaps_k=round(h.k, 4),
        heaps_beta=round(h.beta, 4),
        heaps_r_squared=round(h.r_squared, 4),
        cooccurrence=co,
    )


@app.get("/v1/demo/scenarios", response_model=list[DemoScenario], tags=["demo"])
def demo_scenarios() -> list[DemoScenario]:
    """Six curated bilingual DACH logistics scenarios (German and English) for the console."""
    return list(DEMO_SCENARIOS)


@app.post("/v1/demo/compare", response_model=CompareResponse, tags=["demo"])
def demo_compare(req: OrchestrationRequest, orch: OrchestratorDep) -> CompareResponse:
    """Orchestrate a request and compare it with the pure-LLM baseline, verifier-checked."""
    return compare(orch, req.query)
