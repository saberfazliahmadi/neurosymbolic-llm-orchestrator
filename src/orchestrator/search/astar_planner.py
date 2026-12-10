"""Informed state-space search over tool calls.

:class:`AStarPlanner`
    Graph A* with a closed list and re-opening. Edge cost is
    ``usd + latency_weight * seconds``. The default heuristic is **h_max** on the
    delete relaxation: the cost of the most expensive goal atom when delete lists
    are ignored. h_max is admissible *and* consistent, so A* returns a
    cost-optimal tool path; re-opening is kept so user-supplied (possibly
    inconsistent) heuristics stay correct.

:class:`BeliefStateContingencySolver`
    AND-OR search over *belief states* (sets of possible worlds) for partially
    observable tool outcomes - e.g. whether a customs hold exists is unknown until
    ``InspectCustomsStatus`` runs. Sensing actions split the belief and produce
    conditional branches (``if customs_hold -> FetchCustomsDocs ...``).
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from orchestrator.core.schemas import ConditionalPlan
from orchestrator.planning.strips import GroundAction, PlanningProblem, State

Heuristic = Callable[[State], float]


def _relaxed_costs(
    state: State, actions: Sequence[GroundAction], latency_weight: float, combine: str
) -> dict[str, float]:
    """Fixpoint of atom costs in the delete relaxation (``combine`` = 'max' or 'sum')."""
    cost: dict[str, float] = dict.fromkeys(state, 0.0)
    changed = True
    while changed:
        changed = False
        for a in actions:
            if any(p not in cost for p in a.pre):
                continue
            pre_costs = [cost[p] for p in a.pre]
            base = max(pre_costs, default=0.0) if combine == "max" else sum(pre_costs)
            c = base + a.weighted_cost(latency_weight)
            for atom in a.add:
                if c < cost.get(atom, float("inf")) - 1e-12:
                    cost[atom] = c
                    changed = True
    return cost


def h_max(problem: PlanningProblem, latency_weight: float) -> Heuristic:
    """Admissible and consistent relaxed-plan heuristic (delete effects ignored)."""

    def h(state: State) -> float:
        costs = _relaxed_costs(state, problem.actions, latency_weight, "max")
        return max((costs.get(g, float("inf")) for g in problem.goal), default=0.0)

    return h


def h_add(problem: PlanningProblem, latency_weight: float) -> Heuristic:
    """Informative but *inadmissible* additive heuristic (used only for ordering)."""

    def h(state: State) -> float:
        costs = _relaxed_costs(state, problem.actions, latency_weight, "sum")
        return sum(costs.get(g, float("inf")) for g in problem.goal)

    return h


@dataclass
class SearchResult:
    """Optimal plan with search statistics."""

    plan: list[GroundAction]
    cost: float
    expanded: int
    generated: int
    reopened: int


class SearchError(RuntimeError):
    """Goal unreachable within budget."""


class AStarPlanner:
    """Graph A* over STRIPS states."""

    def __init__(self, latency_weight: float = 0.02, max_expansions: int = 50_000) -> None:
        self.latency_weight = latency_weight
        self.max_expansions = max_expansions

    def search(self, problem: PlanningProblem, heuristic: Heuristic | None = None) -> SearchResult:
        """Return a minimum-cost plan (optimal if ``heuristic`` is admissible)."""
        h = heuristic or h_max(problem, self.latency_weight)
        counter = itertools.count()
        start = problem.init
        g: dict[State, float] = {start: 0.0}
        parent: dict[State, tuple[State, GroundAction] | None] = {start: None}
        h0 = h(start)
        if h0 == float("inf"):
            raise SearchError("goal unreachable even in the delete relaxation")
        open_heap: list[tuple[float, float, int, State]] = [(h0, 0.0, next(counter), start)]
        closed: set[State] = set()
        expanded = generated = reopened = 0
        while open_heap:
            _, g_cur, _, state = heapq.heappop(open_heap)
            if state in closed or g_cur > g[state] + 1e-12:
                continue  # stale heap entry
            if problem.goal <= state:
                return SearchResult(
                    self._reconstruct(parent, state), g_cur, expanded, generated, reopened
                )
            closed.add(state)
            expanded += 1
            if expanded > self.max_expansions:
                break
            for action in problem.actions:
                if not action.applicable(state):
                    continue
                succ = action.apply(state)
                new_g = g_cur + action.weighted_cost(self.latency_weight)
                if new_g < g.get(succ, float("inf")) - 1e-12:
                    if succ in closed:
                        closed.discard(succ)  # inconsistent heuristic: re-open
                        reopened += 1
                    g[succ] = new_g
                    parent[succ] = (state, action)
                    h_succ = h(succ)
                    if h_succ == float("inf"):
                        continue
                    generated += 1
                    heapq.heappush(open_heap, (new_g + h_succ, new_g, next(counter), succ))
        raise SearchError(f"no plan found after {expanded} expansions")

    @staticmethod
    def _reconstruct(
        parent: dict[State, tuple[State, GroundAction] | None], state: State
    ) -> list[GroundAction]:
        plan: list[GroundAction] = []
        node = parent[state]
        while node is not None:
            prev, action = node
            plan.append(action)
            node = parent[prev]
        return plan[::-1]


def uniform_cost_search(problem: PlanningProblem, latency_weight: float = 0.02) -> SearchResult:
    """Dijkstra / UCS baseline (A* with h = 0) used to verify optimality."""
    return AStarPlanner(latency_weight).search(problem, heuristic=lambda _s: 0.0)


# --------------------------------------------------------------------------- contingency


def relevant_atoms(goal: Iterable[str], actions: Sequence[GroundAction]) -> set[str]:
    """Backward relevance closure: atoms that can matter for reaching ``goal``."""
    relevant = set(goal)
    changed = True
    while changed:
        changed = False
        for a in actions:
            if a.add & relevant or a.delete & relevant:
                new = (a.pre | a.neg_pre) - relevant
                if new:
                    relevant |= new
                    changed = True
    return relevant


class BeliefStateContingencySolver:
    """AND-OR search producing a conditional plan that reaches the goal in every world."""

    def __init__(self, latency_weight: float = 0.02, max_depth: int = 14) -> None:
        self.latency_weight = latency_weight
        self.max_depth = max_depth

    def solve(
        self, worlds: Iterable[State], goal: frozenset[str], actions: Sequence[GroundAction]
    ) -> ConditionalPlan:
        """Return a conditional plan valid in all ``worlds`` or raise :class:`SearchError`."""
        belief = frozenset(worlds)
        if not belief:
            raise SearchError("empty belief state")
        relevant = relevant_atoms(goal, actions)
        # Sensing actions are always kept: whether an observation is informative depends
        # on the belief (do the worlds disagree?), which the search checks per node.
        useful = [a for a in actions if (a.add | a.delete) & relevant or a.observes is not None]
        problem = PlanningProblem(frozenset(), goal, tuple(useful))
        self._h = h_add(problem, self.latency_weight)
        self._goal = goal
        self._actions = useful
        plan = self._search(belief, self.max_depth, frozenset())
        if plan is None:
            raise SearchError("no contingency plan within depth bound")
        return plan

    def _ordered(self, belief: frozenset[State]) -> list[GroundAction]:
        def key(a: GroundAction) -> tuple[int, float, str]:
            if a.observes is not None:
                return (0, 0.0, a.name)  # information gathering first
            worst = max(self._h(a.apply(s)) for s in belief)
            return (1, worst + a.weighted_cost(self.latency_weight), a.name)

        return sorted(self._actions, key=key)

    def _search(
        self, belief: frozenset[State], depth: int, path: frozenset[frozenset[State]]
    ) -> ConditionalPlan | None:
        if all(self._goal <= s for s in belief):
            return ConditionalPlan()
        if depth == 0 or belief in path:
            return None
        path = path | {belief}
        for action in self._ordered(belief):
            if not all(action.applicable(s) for s in belief):
                continue
            successors = frozenset(action.apply(s) for s in belief)
            if action.observes is not None:
                fluent = action.observes
                yes = frozenset(s for s in successors if fluent in s)
                no = successors - yes
                if not yes or not no:
                    continue  # observation carries no information here
                plan_yes = self._search(yes, depth - 1, path)
                if plan_yes is None:
                    continue
                plan_no = self._search(no, depth - 1, path)
                if plan_no is None:
                    continue
                return ConditionalPlan(
                    steps=[action.name], branch_on=fluent, if_true=plan_yes, if_false=plan_no
                )
            if successors == belief:
                continue
            sub = self._search(successors, depth - 1, path)
            if sub is not None:
                return ConditionalPlan(
                    steps=[action.name, *sub.steps],
                    branch_on=sub.branch_on,
                    if_true=sub.if_true,
                    if_false=sub.if_false,
                )
        return None


def execute_conditional(
    plan: ConditionalPlan, world: State, actions: Sequence[GroundAction], goal: frozenset[str]
) -> bool:
    """Run a conditional plan in one concrete world; True if all steps apply and goal holds."""
    by_name = {a.name: a for a in actions}
    state = world
    node: ConditionalPlan | None = plan
    while node is not None:
        for name in node.steps:
            action = by_name.get(name)
            if action is None or not action.applicable(state):
                return False
            state = action.apply(state)
        if node.branch_on is None:
            break
        node = node.if_true if node.branch_on in state else node.if_false
    return goal <= state


def conditional_cost(plan: ConditionalPlan, actions: Sequence[GroundAction]) -> tuple[float, float]:
    """``(best_case, worst_case)`` USD cost over the branches of a conditional plan."""
    by_name = {a.name: a for a in actions}
    own = sum(by_name[n].cost_usd for n in plan.steps if n in by_name)
    if plan.branch_on is None or plan.if_true is None or plan.if_false is None:
        return own, own
    t_lo, t_hi = conditional_cost(plan.if_true, actions)
    f_lo, f_hi = conditional_cost(plan.if_false, actions)
    return own + min(t_lo, f_lo), own + max(t_hi, f_hi)
