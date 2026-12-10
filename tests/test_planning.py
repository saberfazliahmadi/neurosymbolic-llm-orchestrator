"""STRIPS domain, partial-order planner and HTN decomposition."""

from __future__ import annotations

import pytest

from orchestrator.planning.htn_planner import (
    LOGISTICS_METHODS,
    LOGISTICS_TASKS,
    CompoundTask,
    HTNError,
    HTNPlanner,
    Method,
)
from orchestrator.planning.pop_planner import (
    PartialOrderPlanner,
    PlanningError,
    all_linearizations,
    plan_from_actions,
    verify_all_linearizations,
)
from orchestrator.planning.strips import (
    ActionSchema,
    GroundAction,
    PlanningProblem,
    default_initial_state,
    eligible_carriers,
    ground_logistics,
    plan_achieves,
    simulate,
)

E = "sh_7"


def _act(
    name: str,
    pre: frozenset[str] = frozenset(),
    add: frozenset[str] = frozenset(),
    delete: frozenset[str] = frozenset(),
) -> GroundAction:
    return GroundAction(name, pre, add, delete)


# --------------------------------------------------------------------------- STRIPS


def test_schema_grounding_respects_types_costs_and_inequality() -> None:
    schema = ActionSchema(
        "Transfer",
        (("?a", "dock"), ("?b", "dock")),
        pre=("free(?b)",),
        add=("moved(?a,?b)",),
        distinct=(("?a", "?b"),),
        cost_usd=1.0,
        cost_by_object={"dock_b": 0.5},
    )
    ground = schema.ground({"dock": ["dock_a", "dock_b"]})
    assert sorted(a.name for a in ground) == ["Transfer(dock_a,dock_b)", "Transfer(dock_b,dock_a)"]
    assert {a.cost_usd for a in ground} == {1.5}


def test_schema_rejects_undeclared_parameter() -> None:
    with pytest.raises(ValueError, match="undeclared"):
        ActionSchema("Bad", (("?s", "shipment"),), pre=("p(?x)",))


def test_negative_preconditions_and_simulation_messages() -> None:
    actions = {a.name: a for a in ground_logistics(E)}
    validate = actions[f"ValidateColdChainSensor({E})"]
    assert not validate.applicable(frozenset({f"firmware_outdated({E})"}))
    ok, _, msg = simulate(frozenset({f"firmware_outdated({E})"}), [validate])
    assert not ok
    assert "blocked-by" in msg
    problem = PlanningProblem(
        frozenset(), frozenset({f"sensor_validated({E})"}), tuple(actions.values())
    )
    assert plan_achieves(problem, [validate])
    assert problem.action(validate.name) is validate
    with pytest.raises(KeyError):
        problem.action("Nope()")


def test_carrier_registry_filter() -> None:
    assert eligible_carriers(["gdp"]) == ["examplecarrier_alpine", "examplecarrier_north"]
    assert eligible_carriers(["gdp", "adr"]) == ["examplecarrier_alpine"]
    assert eligible_carriers() == [
        "examplecarrier_alpine",
        "examplecarrier_north",
        "examplecarrier_rhine",
    ]


# --------------------------------------------------------------------------- POP


def _invoice_problem() -> PlanningProblem:
    init = default_initial_state(E) | {f"customs_hold({E})"}
    goal = frozenset({f"invoice_corrected({E})", f"credit_note_issued({E})"})
    return PlanningProblem(init, goal, ground_logistics(E))


def test_interleaved_goals_produce_only_valid_linearizations() -> None:
    # Two goals whose naive serialisations each clobber the other (the credit note closes
    # the invoice the correction needs; the correction freezes the customs value the
    # release needs). Only the interleaving Release -> Correct -> Credit works.
    problem = _invoice_problem()
    result = PartialOrderPlanner().solve(problem)
    names = [a.name.split("(")[0] for a in result.linearization()]
    assert names == ["ReleaseCustomsHold", "CorrectInvoice", "IssueCreditNote"]
    assert verify_all_linearizations(result, problem.init, problem.goal)
    for order in all_linearizations(result):
        assert plan_achieves(problem, order)


def test_naive_goal_serialisations_fail() -> None:
    problem = _invoice_problem()
    a = {x.name.split("(")[0]: x for x in problem.actions if x.name.endswith(f"({E})")}
    correct_first = [a["CorrectInvoice"], a["ReleaseCustomsHold"], a["IssueCreditNote"]]
    credit_first = [a["ReleaseCustomsHold"], a["IssueCreditNote"], a["CorrectInvoice"]]
    assert not plan_achieves(problem, correct_first)
    assert not plan_achieves(problem, credit_first)


def test_threat_resolution_orders_clobberer_outside_link() -> None:
    # 'consume' needs 'token' from 'make'; 'spoil' deletes 'token' but is required for 'mess'.
    make = _act("make", add=frozenset({"token"}))
    consume = _act("consume", pre=frozenset({"token"}), add=frozenset({"done"}))
    spoil = _act("spoil", add=frozenset({"mess"}), delete=frozenset({"token"}))
    problem = PlanningProblem(frozenset(), frozenset({"done", "mess"}), (make, consume, spoil))
    result = PartialOrderPlanner().solve(problem)
    order = [a.name for a in result.linearization()]
    assert order.index("spoil") < order.index("make") or order.index("spoil") > order.index(
        "consume"
    )
    assert verify_all_linearizations(result, problem.init, problem.goal)
    for link in result.links:
        for sid, step in result.action_steps().items():
            if (
                link.literal.positive
                and link.literal.atom in step.delete
                and sid
                not in (
                    link.producer,
                    link.consumer,
                )
            ):
                before = (sid, link.producer) in _closure(result.orderings)
                after = (link.consumer, sid) in _closure(result.orderings)
                assert before or after


def _closure(pairs: set[tuple[int, int]]) -> set[tuple[int, int]]:
    out = set(pairs)
    changed = True
    while changed:
        changed = False
        for a, b in list(out):
            for c, d in list(out):
                if b == c and (a, d) not in out:
                    out.add((a, d))
                    changed = True
    return out


def test_negative_goal_literal_and_parallel_stages() -> None:
    a = _act("a", add=frozenset({"x"}))
    b = _act("b", add=frozenset({"y"}))
    c = _act("c", pre=frozenset({"x", "y"}), add=frozenset({"z"}), delete=frozenset({"blocker"}))
    problem = PlanningProblem(frozenset({"blocker"}), frozenset({"z"}), (a, b, c))
    result = PartialOrderPlanner().solve(problem)
    assert result.stages() == [["a", "b"], ["c"]]
    assert len(list(all_linearizations(result))) == 2


def test_unsolvable_problem_raises() -> None:
    problem = PlanningProblem(
        frozenset(), frozenset({"impossible"}), (_act("a", add=frozenset({"x"})),)
    )
    with pytest.raises(PlanningError):
        PartialOrderPlanner(max_nodes=200).solve(problem)


def test_plan_from_actions_uses_only_vocabulary() -> None:
    init = default_initial_state(E) | {f"customs_docs({E})"}
    actions = {a.name: a for a in ground_logistics(E)}
    vocab = [actions[f"FileCustomsClearance({E})"]]
    result = plan_from_actions(init, frozenset({f"customs_cleared({E})"}), vocab)
    assert [a.name for a in result.linearization()] == [f"FileCustomsClearance({E})"]


# --------------------------------------------------------------------------- HTN


@pytest.fixture
def htn() -> HTNPlanner:
    return HTNPlanner(LOGISTICS_TASKS, LOGISTICS_METHODS, ground_logistics(E))


def test_htn_reroute_decomposition_reaches_goal(htn: HTNPlanner) -> None:
    init = default_initial_state(E) | {f"customs_cleared({E})"}
    result = htn.decompose("RerouteColdChainShipment", E, init)
    ok, final, _ = simulate(init, result.plan)
    assert ok
    assert result.goal <= final
    assert any("standard_reroute" in t for t in result.trace)
    assert result.cost == pytest.approx(sum(a.cost_usd for a in result.plan))


def test_htn_method_preconditions_select_firmware_branch(htn: HTNPlanner) -> None:
    outdated = default_initial_state(E) | {f"firmware_outdated({E})"}
    names = [a.name.split("(")[0] for a in htn.decompose("PrepareColdChain", E, outdated).plan]
    assert names == ["ApplyFirmwareUpdate", "ValidateColdChainSensor"]
    current = default_initial_state(E)
    names = [a.name.split("(")[0] for a in htn.decompose("PrepareColdChain", E, current).plan]
    assert names == ["ValidateColdChainSensor"]


def test_htn_backtracks_over_bindings_and_reports_failure(htn: HTNPlanner) -> None:
    with pytest.raises(HTNError, match="unknown task"):
        htn.goal_of("FlyToMoon", E)
    no_docks = frozenset(f"carrier_available({c})" for c in ("examplecarrier_north",)) | {
        f"sensor_validated({E})"
    }
    with pytest.raises(HTNError):
        htn.decompose("SecureCapacity", E, no_docks)


def test_htn_depth_bound_stops_recursive_methods() -> None:
    tasks = {"Loop": CompoundTask("Loop", ("never(?s)",), "recursive")}
    methods = [Method("again", "Loop", ("Loop",))]
    planner = HTNPlanner(tasks, methods, [], max_depth=5)
    with pytest.raises(HTNError):
        planner.decompose("Loop", E, frozenset())


def test_htn_rejects_unknown_primitive() -> None:
    tasks = {"T": CompoundTask("T", ("x(?s)",), "")}
    planner = HTNPlanner(tasks, [Method("m", "T", ("not a call",))], [])
    with pytest.raises(HTNError, match="neither compound nor"):
        planner.decompose("T", E, frozenset())
