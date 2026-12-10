"""Allen's interval algebra for SLA, delivery-window and customs-timeline consistency.

Contents
--------
* The 13 basic relations, their inverses and the exact 13x13 composition table.
  The table is stored literally for speed and readability; a unit test re-derives
  it from first principles by enumerating every endpoint configuration of three
  intervals (6 endpoints over 6 integer points realise every qualitative case).
* :class:`AllenNetwork` - a qualitative constraint network with path-consistency
  propagation (Allen's algorithm, PC-2 style queue). Each edge remembers which
  user constraints shaped it, so an emptied edge yields a human-readable conflict
  explanation ("delivery_window before dock_slot contradicts SLA clause 4.2").
* Path consistency is complete for networks of basic relations but not for
  arbitrary disjunctions (full IA consistency is NP-complete). For small SLA
  networks :meth:`AllenNetwork.solve` adds a backtracking search over basic
  refinements, which *is* complete.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import product

from orchestrator.core.schemas import (
    AllenSymbol,
    TemporalConflict,
    TemporalConstraint,
    TemporalInterval,
    TemporalReport,
)

RELATIONS: tuple[AllenSymbol, ...] = (
    "<",
    ">",
    "m",
    "mi",
    "o",
    "oi",
    "s",
    "si",
    "d",
    "di",
    "f",
    "fi",
    "=",
)
"""All 13 basic relations, in canonical order."""

RELATION_NAMES: dict[str, str] = {
    "<": "before", ">": "after", "m": "meets", "mi": "met-by", "o": "overlaps",
    "oi": "overlapped-by", "s": "starts", "si": "started-by", "d": "during",
    "di": "contains", "f": "finishes", "fi": "finished-by", "=": "equals",
}  # fmt: skip

INVERSE: dict[AllenSymbol, AllenSymbol] = {
    "<": ">", ">": "<", "m": "mi", "mi": "m", "o": "oi", "oi": "o",
    "s": "si", "si": "s", "d": "di", "di": "d", "f": "fi", "fi": "f", "=": "=",
}  # fmt: skip

RelSet = frozenset[AllenSymbol]
UNIVERSAL: RelSet = frozenset(RELATIONS)

# fmt: off
#: Exact composition table: _COMPOSITION_ROWS[r1][r2] lists every r with
#: A r1 B and B r2 C  =>  A r C possible.
_COMPOSITION_ROWS: dict[str, dict[str, str]] = {
    "<": {
        "<": "<",
        ">": "< > m mi o oi s si d di f fi =",
        "m": "<",
        "mi": "< m o s d",
        "o": "<",
        "oi": "< m o s d",
        "s": "<",
        "si": "<",
        "d": "< m o s d",
        "di": "<",
        "f": "< m o s d",
        "fi": "<",
        "=": "<",
    },
    ">": {
        "<": "< > m mi o oi s si d di f fi =",
        ">": ">",
        "m": "> mi oi d f",
        "mi": ">",
        "o": "> mi oi d f",
        "oi": ">",
        "s": "> mi oi d f",
        "si": ">",
        "d": "> mi oi d f",
        "di": ">",
        "f": ">",
        "fi": ">",
        "=": ">",
    },
    "m": {
        "<": "<",
        ">": "> mi oi si di",
        "m": "<",
        "mi": "f fi =",
        "o": "<",
        "oi": "o s d",
        "s": "m",
        "si": "m",
        "d": "o s d",
        "di": "<",
        "f": "o s d",
        "fi": "<",
        "=": "m",
    },
    "mi": {
        "<": "< m o di fi",
        ">": ">",
        "m": "s si =",
        "mi": ">",
        "o": "oi d f",
        "oi": ">",
        "s": "oi d f",
        "si": ">",
        "d": "oi d f",
        "di": ">",
        "f": "mi",
        "fi": "mi",
        "=": "mi",
    },
    "o": {
        "<": "<",
        ">": "> mi oi si di",
        "m": "<",
        "mi": "oi si di",
        "o": "< m o",
        "oi": "o oi s si d di f fi =",
        "s": "o",
        "si": "o di fi",
        "d": "o s d",
        "di": "< m o di fi",
        "f": "o s d",
        "fi": "< m o",
        "=": "o",
    },
    "oi": {
        "<": "< m o di fi",
        ">": ">",
        "m": "o di fi",
        "mi": ">",
        "o": "o oi s si d di f fi =",
        "oi": "> mi oi",
        "s": "oi d f",
        "si": "> mi oi",
        "d": "oi d f",
        "di": "> mi oi si di",
        "f": "oi",
        "fi": "oi si di",
        "=": "oi",
    },
    "s": {
        "<": "<",
        ">": ">",
        "m": "<",
        "mi": "mi",
        "o": "< m o",
        "oi": "oi d f",
        "s": "s",
        "si": "s si =",
        "d": "d",
        "di": "< m o di fi",
        "f": "d",
        "fi": "< m o",
        "=": "s",
    },
    "si": {
        "<": "< m o di fi",
        ">": ">",
        "m": "o di fi",
        "mi": "mi",
        "o": "o di fi",
        "oi": "oi",
        "s": "s si =",
        "si": "si",
        "d": "oi d f",
        "di": "di",
        "f": "oi",
        "fi": "di",
        "=": "si",
    },
    "d": {
        "<": "<",
        ">": ">",
        "m": "<",
        "mi": ">",
        "o": "< m o s d",
        "oi": "> mi oi d f",
        "s": "d",
        "si": "> mi oi d f",
        "d": "d",
        "di": "< > m mi o oi s si d di f fi =",
        "f": "d",
        "fi": "< m o s d",
        "=": "d",
    },
    "di": {
        "<": "< m o di fi",
        ">": "> mi oi si di",
        "m": "o di fi",
        "mi": "oi si di",
        "o": "o di fi",
        "oi": "oi si di",
        "s": "o di fi",
        "si": "di",
        "d": "o oi s si d di f fi =",
        "di": "di",
        "f": "oi si di",
        "fi": "di",
        "=": "di",
    },
    "f": {
        "<": "<",
        ">": ">",
        "m": "m",
        "mi": ">",
        "o": "o s d",
        "oi": "> mi oi",
        "s": "d",
        "si": "> mi oi",
        "d": "d",
        "di": "> mi oi si di",
        "f": "f",
        "fi": "f fi =",
        "=": "f",
    },
    "fi": {
        "<": "<",
        ">": "> mi oi si di",
        "m": "m",
        "mi": "oi si di",
        "o": "o",
        "oi": "oi si di",
        "s": "o",
        "si": "di",
        "d": "o s d",
        "di": "di",
        "f": "f fi =",
        "fi": "fi",
        "=": "fi",
    },
    "=": {
        "<": "<",
        ">": ">",
        "m": "m",
        "mi": "mi",
        "o": "o",
        "oi": "oi",
        "s": "s",
        "si": "si",
        "d": "d",
        "di": "di",
        "f": "f",
        "fi": "fi",
        "=": "=",
    },
}
# fmt: on


def _parse_rel_set(text: str) -> RelSet:
    return frozenset(s for s in RELATIONS if s in text.split())


COMPOSITION: dict[tuple[AllenSymbol, AllenSymbol], RelSet] = {
    (a, b): _parse_rel_set(_COMPOSITION_ROWS[a][b]) for a in RELATIONS for b in RELATIONS
}


def relation_between(a: tuple[float, float], b: tuple[float, float]) -> AllenSymbol:
    """Basic Allen relation of two concrete intervals ``(start, end)`` with start < end."""
    (s1, e1), (s2, e2) = a, b
    if e1 < s2:
        return "<"
    if e2 < s1:
        return ">"
    if e1 == s2:
        return "m"
    if e2 == s1:
        return "mi"
    if s1 == s2 and e1 == e2:
        return "="
    if s1 == s2:
        return "s" if e1 < e2 else "si"
    if e1 == e2:
        return "f" if s1 > s2 else "fi"
    if s2 < s1 and e1 < e2:
        return "d"
    if s1 < s2 and e2 < e1:
        return "di"
    if s1 < s2 < e1 < e2:
        return "o"
    return "oi"


def compose(r1: Iterable[AllenSymbol], r2: Iterable[AllenSymbol]) -> RelSet:
    """Composition of two relation sets (union of pairwise basic compositions)."""
    out: set[AllenSymbol] = set()
    r2_list = list(r2)
    for a in r1:
        for b in r2_list:
            out |= COMPOSITION[(a, b)]
            if len(out) == 13:
                return UNIVERSAL
    return frozenset(out)


def inverse(rels: Iterable[AllenSymbol]) -> RelSet:
    """Converse of a relation set."""
    return frozenset(INVERSE[r] for r in rels)


def derive_composition_table(points: int = 6) -> dict[tuple[AllenSymbol, AllenSymbol], RelSet]:
    """Recompute the composition table by brute-force endpoint enumeration (for tests)."""
    intervals = [(float(s), float(e)) for s in range(points) for e in range(points) if s < e]
    acc: dict[tuple[AllenSymbol, AllenSymbol], set[AllenSymbol]] = {
        (a, b): set() for a in RELATIONS for b in RELATIONS
    }
    for x, y, z in product(intervals, repeat=3):
        acc[(relation_between(x, y), relation_between(y, z))].add(relation_between(x, z))
    return {k: frozenset(v) for k, v in acc.items()}


@dataclass
class AllenNetwork:
    """Qualitative interval constraint network with provenance-tracking propagation."""

    nodes: list[str] = field(default_factory=list)
    _rel: dict[tuple[str, str], RelSet] = field(default_factory=dict)
    _why: dict[tuple[str, str], frozenset[str]] = field(default_factory=dict)
    steps: int = 0

    def add_node(self, name: str) -> None:
        """Register an interval variable."""
        if name in self.nodes:
            return
        self.nodes.append(name)
        for other in self.nodes:
            if other == name:
                self._rel[(name, name)] = frozenset({"="})
                self._why[(name, name)] = frozenset()
            else:
                self._rel[(name, other)] = UNIVERSAL
                self._rel[(other, name)] = UNIVERSAL
                self._why[(name, other)] = frozenset()
                self._why[(other, name)] = frozenset()

    def relation(self, a: str, b: str) -> RelSet:
        """Current (propagated) relation set between two nodes."""
        return self._rel[(a, b)]

    def constrain(self, a: str, b: str, rels: Iterable[AllenSymbol], label: str) -> bool:
        """Intersect edge ``a -> b`` with ``rels``; returns False if it becomes empty."""
        self.add_node(a)
        self.add_node(b)
        rel_set = frozenset(rels)
        new = self._rel[(a, b)] & rel_set
        why = self._why[(a, b)] | {label}
        self._set(a, b, new, why)
        return bool(new)

    def _set(self, a: str, b: str, rels: RelSet, why: frozenset[str]) -> None:
        self._rel[(a, b)] = rels
        self._rel[(b, a)] = inverse(rels)
        self._why[(a, b)] = why
        self._why[(b, a)] = why

    def add_interval_facts(self, intervals: Iterable[TemporalInterval]) -> None:
        """Pin the exact basic relation between every pair of concrete intervals."""
        items = list(intervals)
        for iv in items:
            self.add_node(iv.name)
        for i, x in enumerate(items):
            for y in items[i + 1 :]:
                r = relation_between((x.start, x.end), (y.start, y.end))
                label = f"timestamps: {x.name}[{x.start:g},{x.end:g}] vs {y.name}[{y.start:g},{y.end:g}]"
                self.constrain(x.name, y.name, [r], label)

    def propagate(self) -> TemporalConflict | None:
        """Path consistency. Returns the first conflict found, or ``None`` if consistent."""
        for (a, b), rels in self._rel.items():
            if not rels:
                return self._conflict(a, b)
        queue: deque[tuple[str, str]] = deque(
            (a, b) for a in self.nodes for b in self.nodes if a != b
        )
        queued = set(queue)
        while queue:
            i, j = queue.popleft()
            queued.discard((i, j))
            for k in self.nodes:
                if k in (i, j):
                    continue
                for x, y, via in ((i, k, (i, j, k)), (k, j, (k, i, j))):
                    p, q, r = via
                    composed = compose(self._rel[(p, q)], self._rel[(q, r)])
                    current = self._rel[(x, y)]
                    narrowed = current & composed
                    self.steps += 1
                    if narrowed != current:
                        why = self._why[(x, y)] | self._why[(p, q)] | self._why[(q, r)]
                        self._set(x, y, narrowed, why)
                        if not narrowed:
                            return self._conflict(x, y)
                        if (x, y) not in queued:
                            queue.append((x, y))
                            queued.add((x, y))
        return None

    def _conflict(self, a: str, b: str) -> TemporalConflict:
        reasons = sorted(self._why[(a, b)])
        return TemporalConflict(
            source=a,
            target=b,
            contributing_constraints=reasons,
            message=(
                f"No Allen relation between '{a}' and '{b}' satisfies all constraints; "
                f"conflicting sources: {'; '.join(reasons) or 'n/a'}"
            ),
        )

    def solve(self, max_nodes: int = 5_000) -> bool:
        """Complete consistency check: backtracking over basic refinements + path consistency."""
        budget = [max_nodes]

        def search(net: AllenNetwork) -> bool:
            budget[0] -= 1
            if budget[0] < 0 or net.propagate() is not None:
                return False
            open_edges = [
                (a, b)
                for ai, a in enumerate(net.nodes)
                for b in net.nodes[ai + 1 :]
                if len(net._rel[(a, b)]) > 1
            ]
            if not open_edges:
                return True
            a, b = min(open_edges, key=lambda e: len(net._rel[e]))
            for r in sorted(net._rel[(a, b)]):
                child = net.clone()
                child.constrain(a, b, [r], "refinement")
                if search(child):
                    return True
            return False

        return search(self.clone())

    def clone(self) -> AllenNetwork:
        """Deep-enough copy (relation maps are immutable frozensets)."""
        return AllenNetwork(list(self.nodes), dict(self._rel), dict(self._why), self.steps)

    def snapshot(self) -> dict[str, list[AllenSymbol]]:
        """Serialisable view of the upper triangle of the network."""
        out: dict[str, list[AllenSymbol]] = {}
        for ai, a in enumerate(self.nodes):
            for b in self.nodes[ai + 1 :]:
                rels = self._rel[(a, b)]
                if rels != UNIVERSAL:
                    out[f"{a} -> {b}"] = [r for r in RELATIONS if r in rels]
        return out


def check_temporal_consistency(
    intervals: Iterable[TemporalInterval],
    constraints: Iterable[TemporalConstraint],
    exhaustive: bool = True,
) -> TemporalReport:
    """Build a network from concrete intervals and qualitative SLA constraints and check it."""
    net = AllenNetwork()
    net.add_interval_facts(intervals)
    for c in constraints:
        label = c.label or f"{c.source} {{{' '.join(c.relations)}}} {c.target}"
        net.constrain(c.source, c.target, c.relations, label)
    conflict = net.propagate()
    consistent = conflict is None
    if consistent and exhaustive and not net.solve():
        consistent = False
        conflict = TemporalConflict(
            source="*",
            target="*",
            contributing_constraints=sorted(set().union(*net._why.values())),
            message=(
                "Network is path-consistent but no consistent basic refinement was found "
                "within the search budget."
            ),
        )
    return TemporalReport(
        consistent=consistent,
        network=net.snapshot(),
        conflict=conflict,
        propagation_steps=net.steps,
    )
