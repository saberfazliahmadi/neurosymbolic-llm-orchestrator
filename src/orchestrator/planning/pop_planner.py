"""Partial-Order Planner (plan-space search with causal links).

A partial plan is the tuple ``(steps, orderings, causal_links, open_preconditions)``.
The planner repeatedly picks an open precondition, links it to an existing or a
new achiever step, then resolves every *threat* - a step that could fall between
producer and consumer of a causal link and destroy the protected condition - by
**demotion** (threat before producer) or **promotion** (threat after consumer).
Branches that make the ordering cyclic are pruned; the search is best-first over
plan size, so it backtracks across achiever and threat-resolution choices.

Because commitments are only made when a threat forces them, interacting
subgoals whose linear "solve goal 1 then goal 2" decomposition fails in either
order are solved by interleaving, and independent tool
calls stay unordered - which is exactly what makes them safe to run in parallel.

Negative preconditions (ADL) are supported as literals ``not p``: achieved by the
start step if ``p`` is false initially or by any step deleting ``p``, threatened
by steps adding ``p``.
"""

from __future__ import annotations

import heapq
import itertools
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

from orchestrator.planning.strips import GroundAction, PlanningProblem, State, simulate

START = 0
FINISH = 1


class PlanningError(RuntimeError):
    """Raised when no plan exists within the search budget."""


@dataclass(frozen=True, slots=True)
class Literal:
    """Possibly negated ground atom."""

    atom: str
    positive: bool = True

    def __str__(self) -> str:
        return self.atom if self.positive else f"not {self.atom}"


@dataclass(frozen=True, slots=True)
class Link:
    """Causal link: ``producer`` establishes ``literal`` for ``consumer``."""

    producer: int
    literal: Literal
    consumer: int


@dataclass(frozen=True)
class PartialPlan:
    """Immutable plan-space node."""

    steps: tuple[tuple[int, GroundAction], ...]
    orderings: frozenset[tuple[int, int]]
    links: frozenset[Link]
    agenda: tuple[tuple[Literal, int], ...]
    next_id: int

    @property
    def step_map(self) -> dict[int, GroundAction]:
        """Step id -> action."""
        return dict(self.steps)


@dataclass
class POPResult:
    """A complete, threat-free partial-order plan."""

    steps: dict[int, GroundAction]
    orderings: set[tuple[int, int]]
    links: set[Link]
    expanded_nodes: int

    def action_steps(self) -> dict[int, GroundAction]:
        """Steps excluding the dummy start/finish."""
        return {i: a for i, a in self.steps.items() if i not in (START, FINISH)}

    def predecessors(self) -> dict[int, set[int]]:
        """Direct ordering predecessors among action steps."""
        preds: dict[int, set[int]] = defaultdict(set)
        real = self.action_steps()
        for a, b in self.orderings:
            if a in real and b in real:
                preds[b].add(a)
        return preds

    def linearization(self) -> list[GroundAction]:
        """Deterministic topological order (lowest stage, then lowest step id)."""
        return [a for stage in self.stage_ids() for a in (self.steps[i] for i in stage)]

    def stage_ids(self) -> list[list[int]]:
        """Parallel execution batches (lists of step ids).

        A step's stage is one more than the latest stage of its ordering
        predecessors; it is pushed further if it *interferes* with a step already
        in that batch (one deletes what the other needs or adds), so every batch
        is order-independent.
        """
        real = self.action_steps()
        preds = self.predecessors()
        stage_of: dict[int, int] = {}
        batches: list[list[int]] = []
        for sid in _topological(real.keys(), self.orderings):
            stage = max((stage_of[p] + 1 for p in preds.get(sid, ())), default=0)
            while stage < len(batches) and any(
                _interferes(real[sid], real[o]) for o in batches[stage]
            ):
                stage += 1
            while len(batches) <= stage:
                batches.append([])
            batches[stage].append(sid)
            stage_of[sid] = stage
        return [sorted(b) for b in batches]

    def stages(self) -> list[list[str]]:
        """Parallel execution batches as action names."""
        return [[self.steps[i].name for i in batch] for batch in self.stage_ids()]


def _interferes(a: GroundAction, b: GroundAction) -> bool:
    return bool(
        (a.delete & (b.pre | b.add))
        or (b.delete & (a.pre | a.add))
        or (a.add & b.neg_pre)
        or (b.add & a.neg_pre)
    )


def _topological(nodes: Iterable[int], orderings: Iterable[tuple[int, int]]) -> list[int]:
    node_set = set(nodes)
    indeg = dict.fromkeys(node_set, 0)
    succ: dict[int, list[int]] = defaultdict(list)
    for a, b in orderings:
        if a in node_set and b in node_set:
            succ[a].append(b)
            indeg[b] += 1
    ready = sorted(n for n, d in indeg.items() if d == 0)
    out: list[int] = []
    while ready:
        n = ready.pop(0)
        out.append(n)
        for m in succ[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
                ready.sort()
    if len(out) != len(node_set):
        raise PlanningError("ordering constraints are cyclic")
    return out


def _reachable(orderings: frozenset[tuple[int, int]], src: int, dst: int) -> bool:
    if src == dst:
        return True
    succ: dict[int, list[int]] = defaultdict(list)
    for a, b in orderings:
        succ[a].append(b)
    seen = {src}
    queue = deque([src])
    while queue:
        n = queue.popleft()
        for m in succ[n]:
            if m == dst:
                return True
            if m not in seen:
                seen.add(m)
                queue.append(m)
    return False


class PartialOrderPlanner:
    """Best-first plan-space search with threat resolution."""

    def __init__(self, max_nodes: int = 20_000) -> None:
        self.max_nodes = max_nodes

    def solve(self, problem: PlanningProblem) -> POPResult:
        """Return a complete threat-free partial-order plan or raise :class:`PlanningError`."""
        start = GroundAction("START", frozenset(), frozenset(problem.init), frozenset())
        finish = GroundAction("FINISH", frozenset(problem.goal), frozenset(), frozenset())
        root = PartialPlan(
            steps=((START, start), (FINISH, finish)),
            orderings=frozenset({(START, FINISH)}),
            links=frozenset(),
            agenda=tuple((Literal(g), FINISH) for g in sorted(problem.goal)),
            next_id=2,
        )
        counter = itertools.count()
        frontier: list[tuple[int, int, PartialPlan]] = []
        for plan in self._resolve_threats(root):
            heapq.heappush(frontier, (self._priority(plan), next(counter), plan))
        expanded = 0
        while frontier:
            _, _, plan = heapq.heappop(frontier)
            expanded += 1
            if expanded > self.max_nodes:
                break
            if not plan.agenda:
                return POPResult(
                    steps=plan.step_map,
                    orderings=set(plan.orderings),
                    links=set(plan.links),
                    expanded_nodes=expanded,
                )
            for child in self._refine(plan, problem):
                for resolved in self._resolve_threats(child):
                    heapq.heappush(frontier, (self._priority(resolved), next(counter), resolved))
        raise PlanningError(f"no partial-order plan found ({expanded} nodes expanded)")

    @staticmethod
    def _priority(plan: PartialPlan) -> int:
        return 2 * (len(plan.steps) - 2) + len(plan.agenda)

    @staticmethod
    def _achieves(action: GroundAction, step_id: int, lit: Literal, init: State) -> bool:
        if step_id == START:
            return (lit.atom in init) == lit.positive
        return lit.atom in (action.add if lit.positive else action.delete)

    @staticmethod
    def _threatens(action: GroundAction, step_id: int, lit: Literal) -> bool:
        if step_id in (START, FINISH):
            return False
        return lit.atom in (action.delete if lit.positive else action.add)

    def _refine(self, plan: PartialPlan, problem: PlanningProblem) -> Iterator[PartialPlan]:
        """Branch over achievers for the most constrained open precondition."""
        steps = plan.step_map
        options: list[tuple[int, int, list[tuple[int | None, GroundAction]]]] = []
        for idx, (lit, consumer) in enumerate(plan.agenda):
            cands: list[tuple[int | None, GroundAction]] = [
                (sid, act)
                for sid, act in steps.items()
                if sid != consumer
                and self._achieves(act, sid, lit, problem.init)
                and not _reachable(plan.orderings, consumer, sid)
            ]
            cands += [
                (None, act)
                for act in problem.actions
                if lit.atom in (act.add if lit.positive else act.delete)
            ]
            options.append((len(cands), idx, cands))
        _, idx, cands = min(options, key=lambda o: (o[0], o[1]))
        lit, consumer = plan.agenda[idx]
        rest = plan.agenda[:idx] + plan.agenda[idx + 1 :]
        for sid, act in cands:
            if sid is not None:
                orderings = plan.orderings | {(sid, consumer)}
                yield PartialPlan(
                    plan.steps,
                    orderings,
                    plan.links | {Link(sid, lit, consumer)},
                    rest,
                    plan.next_id,
                )
            else:
                new_id = plan.next_id
                orderings = plan.orderings | {(START, new_id), (new_id, FINISH), (new_id, consumer)}
                new_agenda = (
                    rest
                    + tuple((Literal(p), new_id) for p in sorted(act.pre))
                    + tuple((Literal(p, positive=False), new_id) for p in sorted(act.neg_pre))
                )
                yield PartialPlan(
                    (*plan.steps, (new_id, act)),
                    frozenset(orderings),
                    plan.links | {Link(new_id, lit, consumer)},
                    new_agenda,
                    new_id + 1,
                )

    def _resolve_threats(self, plan: PartialPlan) -> Iterator[PartialPlan]:
        """Yield every consistent plan obtained by resolving all threats (DFS over choices)."""
        threat = self._find_threat(plan)
        if threat is None:
            yield plan
            return
        threat_id, link = threat
        for before, after in ((threat_id, link.producer), (link.consumer, threat_id)):
            if before == FINISH or after == START:
                continue
            if _reachable(plan.orderings, after, before):
                continue  # would create a cycle
            child = PartialPlan(
                plan.steps,
                plan.orderings | {(before, after)},
                plan.links,
                plan.agenda,
                plan.next_id,
            )
            yield from self._resolve_threats(child)

    def _find_threat(self, plan: PartialPlan) -> tuple[int, Link] | None:
        steps = plan.step_map
        for link in sorted(plan.links, key=lambda lk: (lk.producer, lk.consumer, lk.literal.atom)):
            for sid, act in steps.items():
                if sid in (link.producer, link.consumer):
                    continue
                if not self._threatens(act, sid, link.literal):
                    continue
                if _reachable(plan.orderings, sid, link.producer) or _reachable(
                    plan.orderings, link.consumer, sid
                ):
                    continue  # already ordered outside the protected interval
                return sid, link
        return None


def all_linearizations(result: POPResult, cap: int = 10_000) -> Iterator[list[GroundAction]]:
    """Enumerate topological orders of the action steps (up to ``cap``)."""
    real = result.action_steps()
    preds: dict[int, set[int]] = {sid: set() for sid in real}
    for a, b in result.orderings:
        if a in real and b in real:
            preds[b].add(a)
    produced = 0

    def rec(placed: list[int], remaining: set[int]) -> Iterator[list[int]]:
        nonlocal produced
        if produced >= cap:
            return
        if not remaining:
            produced += 1
            yield list(placed)
            return
        for sid in sorted(remaining):
            if preds[sid] <= set(placed):
                placed.append(sid)
                remaining.remove(sid)
                yield from rec(placed, remaining)
                remaining.add(sid)
                placed.pop()

    for order in rec([], set(real)):
        yield [real[i] for i in order]


def verify_all_linearizations(
    result: POPResult, init: State, goal: frozenset[str], cap: int = 10_000
) -> bool:
    """True iff every linearization (up to ``cap``) is executable and reaches the goal."""
    for plan in all_linearizations(result, cap):
        ok, final, _ = simulate(init, plan)
        if not ok or not goal <= final:
            return False
    return True


def plan_from_actions(
    init: State, goal: frozenset[str], vocabulary: Sequence[GroundAction], max_nodes: int = 20_000
) -> POPResult:
    """Build a least-commitment partial order using only ``vocabulary`` as achievers."""
    problem = PlanningProblem(init, goal, tuple(dict.fromkeys(vocabulary)))
    return PartialOrderPlanner(max_nodes).solve(problem)
