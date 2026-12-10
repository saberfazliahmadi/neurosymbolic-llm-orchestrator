"""Local search over RAG retrieval hyper-parameters.

The retrieval quality surface (MRR as a function of RRF ``k``, dense weight,
n-gram weight, BM25 parameters and chunk size) is non-convex, discontinuous in
``chunk_size`` and cheap but not free to evaluate - a natural fit for
derivative-free local search. Two optimisers share one search-space definition:

* **Simulated annealing** - Gaussian neighbourhood moves, Metropolis acceptance,
  geometric cooling ``T_{t+1} = alpha * T_t``.
* **Genetic algorithm** - tournament selection, uniform crossover, Gaussian
  mutation and elitism.

Both are seeded, memoise evaluations and log a convergence history.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from orchestrator.retrieval.hybrid_index import (
    Document,
    HybridIndex,
    RetrievalConfig,
    ValidationQuery,
    mean_reciprocal_rank,
)


@dataclass(frozen=True)
class ParamSpec:
    """Box-constrained parameter."""

    name: str
    low: float
    high: float
    integer: bool = False

    def clip(self, value: float) -> float:
        """Project into bounds (and round integers)."""
        v = min(self.high, max(self.low, value))
        return float(round(v)) if self.integer else v

    def sample(self, rng: random.Random) -> float:
        """Uniform sample."""
        return self.clip(rng.uniform(self.low, self.high))


SEARCH_SPACE: tuple[ParamSpec, ...] = (
    ParamSpec("rrf_k", 1, 120, integer=True),
    ParamSpec("dense_weight", 0.0, 1.0),
    ParamSpec("ngram_weight", 0.0, 1.5),
    ParamSpec("bm25_k1", 0.3, 2.5),
    ParamSpec("bm25_b", 0.0, 1.0),
    ParamSpec("chunk_size", 30, 200, integer=True),
)

Params = dict[str, float]
Objective = Callable[[Params], float]


def params_to_config(params: Params, base: RetrievalConfig | None = None) -> RetrievalConfig:
    """Map a parameter vector onto a :class:`RetrievalConfig`."""
    cfg = base or RetrievalConfig()
    return replace(
        cfg,
        rrf_k=params["rrf_k"],
        dense_weight=params["dense_weight"],
        ngram_weight=params["ngram_weight"],
        bm25_k1=params["bm25_k1"],
        bm25_b=params["bm25_b"],
        chunk_size=int(params["chunk_size"]),
    )


def config_to_params(cfg: RetrievalConfig) -> Params:
    """Inverse of :func:`params_to_config`."""
    return {
        "rrf_k": cfg.rrf_k,
        "dense_weight": cfg.dense_weight,
        "ngram_weight": cfg.ngram_weight,
        "bm25_k1": cfg.bm25_k1,
        "bm25_b": cfg.bm25_b,
        "chunk_size": float(cfg.chunk_size),
    }


def retrieval_objective(docs: Sequence[Document], queries: Sequence[ValidationQuery]) -> Objective:
    """MRR@10 objective with memoisation (identical configs are evaluated once)."""
    cache: dict[tuple[float, ...], float] = {}

    def objective(params: Params) -> float:
        key = tuple(round(params[p.name], 4) for p in SEARCH_SPACE)
        if key not in cache:
            cache[key] = mean_reciprocal_rank(HybridIndex(docs, params_to_config(params)), queries)
        return cache[key]

    return objective


@dataclass
class OptimizationResult:
    """Best parameters plus convergence log (best-so-far score per iteration)."""

    best_params: Params
    best_score: float
    initial_score: float
    history: list[float] = field(default_factory=list)
    evaluations: int = 0


class SimulatedAnnealing:
    """Simulated annealing with geometric cooling (maximisation)."""

    def __init__(
        self,
        space: Sequence[ParamSpec] = SEARCH_SPACE,
        t0: float = 0.05,
        alpha: float = 0.93,
        iterations: int = 60,
        step_scale: float = 0.15,
        seed: int = 7,
    ) -> None:
        self.space = list(space)
        self.t0, self.alpha, self.iterations = t0, alpha, iterations
        self.step_scale = step_scale
        self.rng = random.Random(seed)

    def _neighbour(self, params: Params) -> Params:
        out = dict(params)
        spec = self.rng.choice(self.space)  # perturb one coordinate per move
        width = (spec.high - spec.low) * self.step_scale
        out[spec.name] = spec.clip(out[spec.name] + self.rng.gauss(0.0, width))
        return out

    def optimize(self, objective: Objective, start: Params) -> OptimizationResult:
        """Maximise ``objective`` starting from ``start``."""
        current = dict(start)
        current_score = objective(current)
        best, best_score = dict(current), current_score
        result = OptimizationResult(best, best_score, current_score, [best_score], 1)
        temperature = self.t0
        for _ in range(self.iterations):
            candidate = self._neighbour(current)
            score = objective(candidate)
            result.evaluations += 1
            delta = score - current_score
            if delta >= 0 or self.rng.random() < math.exp(delta / max(temperature, 1e-9)):
                current, current_score = candidate, score
                if score > best_score:
                    best, best_score = dict(candidate), score
            temperature *= self.alpha
            result.history.append(best_score)
        result.best_params, result.best_score = best, best_score
        return result


class GeneticAlgorithm:
    """Real-coded GA: tournament selection, uniform crossover, Gaussian mutation, elitism."""

    def __init__(
        self,
        space: Sequence[ParamSpec] = SEARCH_SPACE,
        population: int = 12,
        generations: int = 8,
        elite: int = 2,
        tournament: int = 3,
        mutation_rate: float = 0.25,
        mutation_scale: float = 0.12,
        seed: int = 11,
    ) -> None:
        if elite >= population:
            raise ValueError("elite must be smaller than population")
        self.space = list(space)
        self.population, self.generations = population, generations
        self.elite, self.tournament = elite, tournament
        self.mutation_rate, self.mutation_scale = mutation_rate, mutation_scale
        self.rng = random.Random(seed)

    def _select(self, scored: list[tuple[float, Params]]) -> Params:
        contestants = self.rng.sample(scored, k=min(self.tournament, len(scored)))
        return max(contestants, key=lambda sp: sp[0])[1]

    def _crossover(self, a: Params, b: Params) -> Params:
        return {s.name: (a if self.rng.random() < 0.5 else b)[s.name] for s in self.space}

    def _mutate(self, p: Params) -> Params:
        out = dict(p)
        for s in self.space:
            if self.rng.random() < self.mutation_rate:
                out[s.name] = s.clip(
                    out[s.name] + self.rng.gauss(0, (s.high - s.low) * self.mutation_scale)
                )
        return out

    def optimize(
        self, objective: Objective, seed_params: Params | None = None
    ) -> OptimizationResult:
        """Maximise ``objective``; ``seed_params`` (if given) joins the initial population."""
        pop: list[Params] = [
            {s.name: s.sample(self.rng) for s in self.space} for _ in range(self.population)
        ]
        if seed_params is not None:
            pop[0] = dict(seed_params)
        scored = sorted(((objective(p), p) for p in pop), key=lambda sp: -sp[0])
        initial = objective(seed_params) if seed_params is not None else scored[-1][0]
        result = OptimizationResult(
            dict(scored[0][1]), scored[0][0], initial, [scored[0][0]], len(pop)
        )
        for _ in range(self.generations):
            nxt = [dict(p) for _, p in scored[: self.elite]]
            while len(nxt) < self.population:
                child = self._mutate(self._crossover(self._select(scored), self._select(scored)))
                nxt.append(child)
            scored = sorted(((objective(p), p) for p in nxt), key=lambda sp: -sp[0])
            result.evaluations += len(nxt)
            if scored[0][0] > result.best_score:
                result.best_score, result.best_params = scored[0][0], dict(scored[0][1])
            result.history.append(result.best_score)
        return result
