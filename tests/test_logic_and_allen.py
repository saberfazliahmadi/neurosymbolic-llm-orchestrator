"""Horn engine (FC/BC agreement, unification, termination) and Allen interval algebra."""

from __future__ import annotations

import itertools

import pytest

from orchestrator.core.schemas import TemporalConstraint, TemporalInterval
from orchestrator.logic.allen_temporal import (
    COMPOSITION,
    INVERSE,
    RELATIONS,
    UNIVERSAL,
    AllenNetwork,
    check_temporal_consistency,
    compose,
    derive_composition_table,
    inverse,
    relation_between,
)
from orchestrator.logic.horn_engine import (
    Atom,
    Const,
    KnowledgeBase,
    Rule,
    Var,
    build_dach_kb,
    check_compliance,
    parse_atom,
    parse_clause,
    parse_term,
    standardize_apart,
    substitute,
    unify,
)

# --------------------------------------------------------------------------- parsing / unification


def test_parse_terms_atoms_and_clauses() -> None:
    assert parse_term("S") == Var("S")
    assert parse_term("_X") == Var("_X")
    assert parse_term("hamburg") == Const("hamburg")
    atom = parse_atom("located_in(hamburg, de)")
    assert atom == Atom("located_in", (Const("hamburg"), Const("de")))
    rule = parse_clause("p(X) :- q(X, Y), r(Y).", name="demo")
    assert isinstance(rule, Rule)
    assert rule.name == "demo"
    assert len(rule.body) == 2
    assert str(rule) == "p(X) :- q(X, Y), r(Y)"


@pytest.mark.parametrize("bad", ["p", "p()", "P(a)", "p(a b)", "p(a"])
def test_parse_rejects_malformed_atoms(bad: str) -> None:
    with pytest.raises(ValueError, match=r"invalid|at least one"):
        parse_atom(bad)


def test_unification() -> None:
    x, y = Var("X"), Var("Y")
    theta = unify(Atom("p", (x, Const("b"))), Atom("p", (Const("a"), y)))
    assert theta == {x: Const("a"), y: Const("b")}
    assert unify(Atom("p", (Const("a"),)), Atom("p", (Const("b"),))) is None
    assert unify(Atom("p", (x,)), Atom("q", (x,))) is None
    chained = unify(Atom("p", (x, x)), Atom("p", (y, Const("c"))))
    assert chained is not None
    assert substitute(Atom("p", (x, y)), chained) == Atom("p", (Const("c"), Const("c")))


def test_standardize_apart_renames_consistently() -> None:
    rule = parse_clause("p(X) :- q(X, Y)")
    assert isinstance(rule, Rule)
    fresh, back = standardize_apart(rule)
    assert fresh.head.args[0] != Var("X")
    assert back[fresh.head.args[0]] == Var("X")  # type: ignore[index]
    assert fresh.body[0].args[0] == fresh.head.args[0]


def test_tell_validates_ground_facts_and_range_restriction() -> None:
    kb = KnowledgeBase()
    with pytest.raises(ValueError, match="ground"):
        kb.tell("p(X)")
    with pytest.raises(ValueError, match="range-restricted"):
        kb.tell("p(X, Y) :- q(X)")


# --------------------------------------------------------------------------- inference


def _shipment_kb() -> KnowledgeBase:
    kb = build_dach_kb()
    kb.tell_many(
        [
            "origin_city(sh_1, hamburg)",
            "destination_city(sh_1, zuerich)",
            "carries(sh_1, pharma_cold)",
            "booked_with(sh_1, examplecarrier_north)",
            "certified(examplecarrier_north, gdp)",
            "provides(examplecarrier_north, live_telemetry)",
            "origin_city(sh_2, wien)",
            "destination_city(sh_2, salzburg)",
            "carries(sh_2, lithium_batteries)",
            "booked_with(sh_2, examplecarrier_rhine)",
            "high_value(sh_2)",
            "approved_by(sh_2, finance)",
        ]
    )
    return kb


def test_forward_and_backward_chaining_agree_on_all_ground_atoms() -> None:
    kb = _shipment_kb()
    derived = kb.forward_chain()
    for atom in derived:
        assert kb.prove(atom) is not None, atom
    # Open queries: BC answers must equal the FC fixpoint restricted to the predicate.
    for pred, arity in {(a.predicate, len(a.args)) for a in derived}:
        query = Atom(pred, tuple(Var(f"V{i}") for i in range(arity)))
        bc = {proof.atom for _, proof in kb.ask(query).answers}
        fc = {a for a in derived if a.predicate == pred}
        assert bc == fc, pred
    # Negative ground queries agree too.
    assert kb.prove("requires(sh_2, customs_declaration)") is None
    assert parse_atom("requires(sh_2, customs_declaration)") not in derived


def test_backward_chaining_is_complete_for_left_recursion_with_cycles() -> None:
    kb = KnowledgeBase()
    kb.tell("reach(X, Y) :- link(X, Y)", name="base")
    kb.tell("reach(X, Y) :- reach(X, Z), link(Z, Y)", name="step")
    kb.tell_many(["link(a, b)", "link(b, c)", "link(c, a)", "link(c, d)"])
    answers = {b["Y"] for b, _ in kb.ask("reach(a, Y)").answers}
    assert answers == {"a", "b", "c", "d"}
    fc = {str(a) for a in kb.forward_chain() if a.predicate == "reach"}
    assert len(fc) == 3 * 4 + 0  # a, b, c each reach {a, b, c, d}; d reaches nothing
    assert kb.prove("reach(d, a)") is None


def test_symmetric_rule_terminates() -> None:
    kb = KnowledgeBase()
    kb.tell("partner(X, Y) :- partner(Y, X)")
    kb.tell("partner(examplecarrier_north, examplecarrier_alpine)")
    assert kb.prove("partner(examplecarrier_alpine, examplecarrier_north)") is not None
    assert kb.prove("partner(examplecarrier_alpine, examplecarrier_rhine)") is None


def test_proof_tree_records_rules_bindings_and_facts() -> None:
    kb = _shipment_kb()
    proof = kb.prove("requires(sh_1, customs_declaration)")
    assert proof is not None
    assert proof.rule == "req_customs"
    assert {"border_export", "geo_origin", "geo_destination"} <= proof.rules_used()
    assert proof.depth() >= 4
    model = proof.to_model()
    assert model.substitution["S"] == "sh_1"
    leaves: list[str] = []

    def collect(node: object) -> None:
        from orchestrator.core.schemas import ProofNode

        assert isinstance(node, ProofNode)
        if not node.children:
            assert node.rule == "fact"
            leaves.append(node.goal)
        for c in node.children:
            collect(c)

    collect(model)
    assert "located_in(zuerich, ch)" in leaves


def test_memoisation_and_invalidation() -> None:
    kb = _shipment_kb()
    first = kb.ask("requires(sh_1, R)")
    assert len(kb.ask("requires(sh_1, R)").answers) == len(first.answers)
    kb.tell("high_value(sh_1)")
    assert len(kb.ask("requires(sh_1, R)").answers) == len(first.answers) + 1
    clone = kb.copy()
    assert clone.facts == kb.facts
    assert len(clone.rules) == len(kb.rules)


def test_check_compliance_closed_world() -> None:
    kb = _shipment_kb()
    report = check_compliance(kb, "sh_1")
    status = {r.requirement: r.satisfied for r in report.requirements}
    assert status == {"customs_declaration": False, "gdp_carrier": True, "temperature_log": True}
    assert not report.compliant
    report2 = check_compliance(kb, "sh_2")
    status2 = {r.requirement: r.satisfied for r in report2.requirements}
    assert status2 == {"adr_carrier": False, "dual_approval": False}
    assert report.derived_fact_count > len(kb.facts)


# --------------------------------------------------------------------------- Allen algebra


def test_thirteen_relations_and_inverse_involution() -> None:
    assert len(RELATIONS) == 13
    assert len(set(RELATIONS)) == 13
    for r in RELATIONS:
        assert INVERSE[INVERSE[r]] == r


def test_composition_table_matches_first_principles_derivation() -> None:
    assert derive_composition_table() == COMPOSITION


def test_composition_identity_and_non_empty_entries() -> None:
    for r in RELATIONS:
        assert COMPOSITION[("=", r)] == frozenset({r})
        assert COMPOSITION[(r, "=")] == frozenset({r})
        for s in RELATIONS:
            assert COMPOSITION[(r, s)]


def test_composition_inverse_symmetry() -> None:
    # (r1 ; r2)^-1 == r2^-1 ; r1^-1 for every pair.
    for r1, r2 in itertools.product(RELATIONS, repeat=2):
        assert inverse(COMPOSITION[(r1, r2)]) == COMPOSITION[(INVERSE[r2], INVERSE[r1])]


def test_known_table_entries() -> None:
    assert COMPOSITION[("<", "<")] == frozenset({"<"})
    assert COMPOSITION[("m", "m")] == frozenset({"<"})
    assert COMPOSITION[("d", "d")] == frozenset({"d"})
    assert COMPOSITION[("<", ">")] == UNIVERSAL
    assert COMPOSITION[("o", "o")] == frozenset({"<", "m", "o"})
    assert compose(["<", "m"], ["<"]) == frozenset({"<"})


@pytest.mark.parametrize(
    ("a", "b", "rel"),
    [
        ((0, 1), (2, 3), "<"),
        ((2, 3), (0, 1), ">"),
        ((0, 2), (2, 3), "m"),
        ((2, 3), (0, 2), "mi"),
        ((0, 2), (1, 3), "o"),
        ((1, 3), (0, 2), "oi"),
        ((0, 1), (0, 3), "s"),
        ((0, 3), (0, 1), "si"),
        ((1, 2), (0, 3), "d"),
        ((0, 3), (1, 2), "di"),
        ((2, 3), (0, 3), "f"),
        ((0, 3), (2, 3), "fi"),
        ((0, 3), (0, 3), "="),
    ],
)
def test_relation_between_covers_all_relations(
    a: tuple[float, float], b: tuple[float, float], rel: str
) -> None:
    assert relation_between(a, b) == rel
    assert relation_between(b, a) == INVERSE[rel]


def test_multi_hop_propagation_narrows_relations() -> None:
    net = AllenNetwork()
    net.constrain("inspection", "unloading", ["<", "m"], "SLA 1")
    net.constrain("unloading", "dock_slot", ["d", "s", "f", "="], "SLA 2")
    assert net.propagate() is None
    assert net.relation("inspection", "dock_slot") == frozenset({"<", "m", "o", "s", "d"})
    assert net.relation("dock_slot", "inspection") == inverse({"<", "m", "o", "s", "d"})


def test_cycle_contradiction_with_provenance() -> None:
    net = AllenNetwork()
    net.constrain("loading", "inspection", ["<"], "c1")
    net.constrain("inspection", "pickup", ["<"], "c2")
    net.constrain("pickup", "loading", ["<"], "c3")
    conflict = net.propagate()
    assert conflict is not None
    assert set(conflict.contributing_constraints) == {"c1", "c2", "c3"}
    assert "c1" in conflict.message


def test_direct_empty_edge_is_reported() -> None:
    net = AllenNetwork()
    assert not net.constrain("a", "b", ["<"], "x") or not net.constrain("a", "b", [">"], "y")
    assert net.propagate() is not None


def test_concrete_intervals_conflicting_with_sla() -> None:
    report = check_temporal_consistency(
        [
            TemporalInterval(name="window", start=8, end=12),
            TemporalInterval(name="slot", start=11, end=13),
        ],
        [
            TemporalConstraint(
                source="slot",
                target="window",
                relations=["d", "s", "f", "="],
                label="slot in window",
            )
        ],
    )
    assert not report.consistent
    assert report.conflict is not None
    assert "slot in window" in report.conflict.contributing_constraints


def test_consistent_network_and_exhaustive_solver() -> None:
    report = check_temporal_consistency(
        [
            TemporalInterval(name="pickup", start=6, end=7),
            TemporalInterval(name="transit", start=7, end=15),
        ],
        [TemporalConstraint(source="transit", target="pickup", relations=["mi"])],
    )
    assert report.consistent
    assert report.network["pickup -> transit"] == ["m"]
    net = AllenNetwork()
    net.constrain("a", "b", ["<", ">"], "x")
    net.constrain("b", "c", ["<", ">"], "y")
    net.constrain("a", "c", ["m"], "z")
    assert net.solve()
    net.add_node("a")  # idempotent
    assert net.nodes == ["a", "b", "c"]


def test_exhaustive_search_respects_budget() -> None:
    net = AllenNetwork()
    for x, y in itertools.combinations("abcd", 2):
        net.constrain(x, y, ["<", ">", "o", "oi"], f"{x}{y}")
    assert net.solve()
    assert not net.solve(max_nodes=0)
