"""A* optimality / admissibility, belief-state contingency planning, SA and GA."""

from __future__ import annotations

import random

import pytest

from orchestrator.core.schemas import ConditionalPlan
from orchestrator.planning.strips import (
    GroundAction,
    PlanningProblem,
    default_initial_state,
    ground_logistics,
    plan_achieves,
)
from orchestrator.search.astar_planner import (
    AStarPlanner,
    BeliefStateContingencySolver,
    SearchError,
    conditional_cost,
    execute_conditional,
    h_add,
    h_max,
    relevant_atoms,
    uniform_cost_search,
)
from orchestrator.search.local_optimizer import (
    SEARCH_SPACE,
    GeneticAlgorithm,
    ParamSpec,
    SimulatedAnnealing,
    config_to_params,
    params_to_config,
)

E = "sh_3"
W = 0.02


def _random_problem(seed: int, atoms: int = 7, n_actions: int = 14) -> PlanningProblem:
    rng = random.Random(seed)
    names = [f"f{i}" for i in range(atoms)]
    actions = []
    for i in range(n_actions):
        pre = frozenset(rng.sample(names, rng.randint(0, 2)))
        add = frozenset(rng.sample(names, rng.randint(1, 2))) - pre
        delete = frozenset(rng.sample(sorted(set(names) - add), rng.randint(0, 1)))
        actions.append(
            GroundAction(
                f"a{i}",
                pre,
                add or frozenset({names[i % atoms]}),
                delete,
                cost_usd=round(rng.uniform(0.1, 3.0), 2),
                latency_s=rng.uniform(0, 60),
            )
        )
    init = frozenset(rng.sample(names, 2))
    goal = frozenset(rng.sample(sorted(set(names) - init), 2))
    return PlanningProblem(init, goal, tuple(actions))


def _reachable_states(problem: PlanningProblem, limit: int = 200) -> list[frozenset[str]]:
    seen, frontier = {problem.init}, [problem.init]
    while frontier and len(seen) < limit:
        s = frontier.pop()
        for a in problem.actions:
            if a.applicable(s):
                t = a.apply(s)
                if t not in seen:
                    seen.add(t)
                    frontier.append(t)
    return list(seen)


@pytest.mark.parametrize("seed", range(25))
def test_astar_matches_ucs_and_h_max_is_admissible(seed: int) -> None:
    problem = _random_problem(seed)
    try:
        ucs = uniform_cost_search(problem, W)
    except SearchError:
        with pytest.raises(SearchError):
            AStarPlanner(W).search(problem)
        return
    astar = AStarPlanner(W).search(problem)
    assert astar.cost == pytest.approx(ucs.cost)
    assert plan_achieves(problem, astar.plan)
    assert astar.expanded <= ucs.expanded
    h = h_max(problem, W)
    for state in _reachable_states(problem, 40):
        sub = PlanningProblem(state, problem.goal, problem.actions)
        try:
            h_star = uniform_cost_search(sub, W).cost
        except SearchError:
            continue
        assert h(state) <= h_star + 1e-9


def test_h_add_is_inadmissible_but_still_yields_valid_plan() -> None:
    a = GroundAction("both", frozenset(), frozenset({"x", "y"}), frozenset(), cost_usd=1.0)
    problem = PlanningProblem(frozenset(), frozenset({"x", "y"}), (a,))
    assert h_add(problem, W)(frozenset()) == pytest.approx(2.0)  # > h* = 1
    assert h_max(problem, W)(frozenset()) == pytest.approx(1.0)
    result = AStarPlanner(W).search(problem, h_add(problem, W))
    assert [s.name for s in result.plan] == ["both"]


def test_astar_on_logistics_prefers_cheapest_weighted_carrier() -> None:
    init = default_initial_state(E) | {f"customs_cleared({E})"}
    goal = frozenset({f"dispatched({E})"})
    problem = PlanningProblem(
        init, goal, ground_logistics(E, ["examplecarrier_north", "examplecarrier_alpine"])
    )
    astar = AStarPlanner(W).search(problem)
    ucs = uniform_cost_search(problem, W)
    assert astar.cost == pytest.approx(ucs.cost)
    assert any("examplecarrier_north" in a.name for a in astar.plan)
    assert astar.expanded < ucs.expanded


def test_unreachable_goal_detected_by_relaxation() -> None:
    problem = PlanningProblem(frozenset(), frozenset({"never"}), ())
    with pytest.raises(SearchError, match="relaxation"):
        AStarPlanner(W).search(problem)


def test_expansion_budget() -> None:
    problem = _random_problem(3)
    with pytest.raises(SearchError):
        AStarPlanner(W, max_expansions=0).search(
            PlanningProblem(
                problem.init,
                frozenset({"f0", "f1", "f2", "f3", "f4", "f5", "f6"}) - problem.init,
                problem.actions,
            )
        )


# --------------------------------------------------------------------------- contingency


def _customs_worlds() -> list[frozenset[str]]:
    base = default_initial_state(E) | {
        f"customs_docs({E})",
        f"customs_cleared({E})",
        f"sensor_validated({E})",
    }
    return [base | {f"customs_hold({E})"}, base]


def test_contingency_plan_senses_and_branches() -> None:
    worlds = _customs_worlds()
    goal = frozenset({f"dispatched({E})"})
    actions = ground_logistics(E)
    plan = BeliefStateContingencySolver(W).solve(worlds, goal, actions)
    assert plan.branch_on == f"customs_hold({E})"
    for w in worlds:
        assert execute_conditional(plan, w, actions, goal)
    lo, hi = conditional_cost(plan, actions)
    assert lo <= hi


def test_conformant_case_needs_no_branch() -> None:
    worlds = _customs_worlds()
    goal = frozenset({f"customs_cleared({E})"})
    plan = BeliefStateContingencySolver(W).solve(worlds, goal, ground_logistics(E))
    assert plan.branch_on is None
    assert plan.steps == []


def test_contingency_failure_modes() -> None:
    with pytest.raises(SearchError, match="empty"):
        BeliefStateContingencySolver(W).solve([], frozenset({"x"}), ())
    with pytest.raises(SearchError):
        BeliefStateContingencySolver(W, max_depth=2).solve(
            [frozenset()], frozenset({f"dispatched({E})"}), ground_logistics(E)
        )


def test_execute_conditional_rejects_unknown_or_inapplicable_steps() -> None:
    actions = ground_logistics(E)
    assert not execute_conditional(
        ConditionalPlan(steps=["Ghost()"]), frozenset(), actions, frozenset()
    )
    file_ = f"FileCustomsClearance({E})"
    assert not execute_conditional(
        ConditionalPlan(steps=[file_]), frozenset(), actions, frozenset()
    )


def test_relevant_atoms_closure() -> None:
    rel = relevant_atoms({f"customs_cleared({E})"}, ground_logistics(E))
    assert f"customs_docs({E})" in rel
    assert "dock_free(dock_a)" not in rel


# --------------------------------------------------------------------------- local search


def _bowl(params: dict[str, float]) -> float:
    """Concave toy objective with optimum inside the box (dense_weight=0.7, rrf_k=40)."""
    return -((params["dense_weight"] - 0.7) ** 2) - ((params["rrf_k"] - 40) / 100) ** 2


def test_param_conversion_roundtrip_and_clipping() -> None:
    params = config_to_params(params_to_config({s.name: s.low for s in SEARCH_SPACE}))
    assert params["chunk_size"] == int(params["chunk_size"])
    spec = ParamSpec("x", 0.0, 1.0)
    assert spec.clip(5) == 1.0
    assert spec.clip(-5) == 0.0
    spec_int = ParamSpec("n", 1, 9, integer=True)
    assert spec_int.clip(4.6) == 5


def test_simulated_annealing_improves_and_is_monotone() -> None:
    start = {s.name: s.low for s in SEARCH_SPACE}
    result = SimulatedAnnealing(iterations=300, seed=1).optimize(_bowl, start)
    assert result.best_score > result.initial_score
    assert result.best_score > -0.02
    assert all(b >= a for a, b in zip(result.history, result.history[1:], strict=False))
    assert result.evaluations == 301


def test_genetic_algorithm_improves_and_keeps_elite() -> None:
    start = {s.name: s.low for s in SEARCH_SPACE}
    result = GeneticAlgorithm(population=16, generations=15, seed=2).optimize(_bowl, start)
    assert result.best_score > result.initial_score
    assert all(b >= a for a, b in zip(result.history, result.history[1:], strict=False))
    with pytest.raises(ValueError, match="elite"):
        GeneticAlgorithm(population=2, elite=2)
