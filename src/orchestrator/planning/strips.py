"""Typed STRIPS/ADL action schemas for logistics tool calls.

Each enterprise tool (``LockDockSlot``, ``FileCustomsClearance`` ...) is modelled as
an action schema with typed parameters, positive/negative preconditions, add and
delete lists, inequality constraints and explicit USD cost / latency. Grounding
against a typed object universe yields :class:`GroundAction` instances used by
the POP, HTN and A* planners and by the execution guard.

Atoms are plain strings such as ``dock_locked(sh_1,dock_a)`` - cheap to hash and
trivially serialisable into audit logs.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

State = frozenset[str]
_PARAM_RE = re.compile(r"\?[a-z_]+")


@dataclass(frozen=True)
class GroundAction:
    """Fully instantiated action."""

    name: str
    pre: frozenset[str]
    add: frozenset[str]
    delete: frozenset[str]
    neg_pre: frozenset[str] = frozenset()
    cost_usd: float = 0.0
    latency_s: float = 0.0
    observes: str | None = None
    """For sensing actions: the fluent whose truth value is revealed."""

    def applicable(self, state: State) -> bool:
        """All positive preconditions hold and no negative precondition holds."""
        return self.pre <= state and not (self.neg_pre & state)

    def apply(self, state: State) -> State:
        """Successor state ``(s - del) | add``."""
        return (state - self.delete) | self.add

    def weighted_cost(self, latency_weight: float) -> float:
        """Scalar cost combining USD and latency (USD per second of latency)."""
        return self.cost_usd + latency_weight * self.latency_s

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class ActionSchema:
    """Parameterised action. Templates reference parameters as ``?name``."""

    name: str
    params: tuple[tuple[str, str], ...]
    """``(variable, type)`` pairs, e.g. ``(("?s", "shipment"), ("?c", "carrier"))``."""
    pre: tuple[str, ...] = ()
    add: tuple[str, ...] = ()
    delete: tuple[str, ...] = ()
    neg_pre: tuple[str, ...] = ()
    distinct: tuple[tuple[str, str], ...] = ()
    """Inequality constraints ``?x != ?y`` (ADL extension)."""
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cost_by_object: Mapping[str, float] = field(default_factory=dict)
    """Extra USD cost when a given object is bound (e.g. premium carrier)."""
    latency_by_object: Mapping[str, float] = field(default_factory=dict)
    observes: str | None = None

    def __post_init__(self) -> None:
        declared = {p for p, _ in self.params}
        for template in (*self.pre, *self.add, *self.delete, *self.neg_pre):
            for var in _PARAM_RE.findall(template):
                if var not in declared:
                    raise ValueError(f"{self.name}: undeclared parameter {var} in {template!r}")

    def ground(self, objects: Mapping[str, Sequence[str]]) -> list[GroundAction]:
        """All type-correct instantiations satisfying the inequality constraints."""
        domains = [objects.get(t, ()) for _, t in self.params]
        out: list[GroundAction] = []
        for combo in itertools.product(*domains):
            binding = {p: o for (p, _), o in zip(self.params, combo, strict=True)}
            if any(binding[a] == binding[b] for a, b in self.distinct):
                continue
            out.append(self._instantiate(binding))
        return out

    def _instantiate(self, binding: Mapping[str, str]) -> GroundAction:
        def sub(templates: Iterable[str]) -> frozenset[str]:
            return frozenset(_PARAM_RE.sub(lambda m: binding[m.group(0)], t) for t in templates)

        args = [binding[p] for p, _ in self.params]
        extra_cost = sum(self.cost_by_object.get(o, 0.0) for o in args)
        extra_lat = sum(self.latency_by_object.get(o, 0.0) for o in args)
        observes = (
            _PARAM_RE.sub(lambda m: binding[m.group(0)], self.observes) if self.observes else None
        )
        return GroundAction(
            name=f"{self.name}({','.join(args)})",
            pre=sub(self.pre),
            add=sub(self.add),
            delete=sub(self.delete),
            neg_pre=sub(self.neg_pre),
            cost_usd=round(self.cost_usd + extra_cost, 4),
            latency_s=self.latency_s + extra_lat,
            observes=observes,
        )


@dataclass(frozen=True)
class PlanningProblem:
    """Initial state, goal and ground actions."""

    init: State
    goal: frozenset[str]
    actions: tuple[GroundAction, ...]

    def action(self, name: str) -> GroundAction:
        """Look up a ground action by name."""
        for a in self.actions:
            if a.name == name:
                return a
        raise KeyError(name)


def simulate(init: State, plan: Sequence[GroundAction]) -> tuple[bool, State, str]:
    """Execute a linear plan; returns ``(ok, final_state, message)``."""
    state = init
    for i, action in enumerate(plan):
        if not action.applicable(state):
            missing = sorted(action.pre - state)
            blocked = sorted(action.neg_pre & state)
            return False, state, f"step {i} {action.name}: missing {missing} blocked-by {blocked}"
        state = action.apply(state)
    return True, state, "ok"


def plan_achieves(problem: PlanningProblem, plan: Sequence[GroundAction]) -> bool:
    """True if ``plan`` is executable from ``init`` and reaches the goal."""
    ok, final, _ = simulate(problem.init, plan)
    return ok and problem.goal <= final


# --------------------------------------------------------------------------- logistics domain

LOGISTICS_SCHEMAS: tuple[ActionSchema, ...] = (
    ActionSchema(
        "FetchCustomsDocs", (("?s", "shipment"),),
        add=("customs_docs(?s)",), cost_usd=0.40, latency_s=20,
    ),
    ActionSchema(
        "InspectCustomsStatus", (("?s", "shipment"),),
        add=("customs_status_known(?s)",), cost_usd=0.25, latency_s=15,
        observes="customs_hold(?s)",
    ),
    ActionSchema(
        "FileCustomsClearance", (("?s", "shipment"),),
        pre=("customs_docs(?s)",), add=("customs_cleared(?s)",),
        delete=("customs_hold(?s)",), cost_usd=1.20, latency_s=60,
    ),
    ActionSchema(
        "ReleaseCustomsHold", (("?s", "shipment"),),
        pre=("customs_hold(?s)", "customs_value_editable(?s)"),
        add=("customs_hold_released(?s)",), delete=("customs_hold(?s)",),
        cost_usd=0.80, latency_s=45,
    ),
    ActionSchema(
        "CorrectInvoice", (("?s", "shipment"),),
        pre=("invoice_open(?s)", "customs_value_editable(?s)"),
        add=("invoice_corrected(?s)",), delete=("customs_value_editable(?s)",),
        cost_usd=0.30, latency_s=10,
    ),
    ActionSchema(
        "IssueCreditNote", (("?s", "shipment"),),
        pre=("invoice_open(?s)", "customs_hold_released(?s)"),
        add=("credit_note_issued(?s)",), delete=("invoice_open(?s)",),
        cost_usd=0.30, latency_s=10,
    ),
    ActionSchema(
        "ReadSensorFirmwareVersion", (("?s", "shipment"),),
        add=("firmware_status_known(?s)",), cost_usd=0.02, latency_s=2,
        observes="firmware_outdated(?s)",
    ),
    ActionSchema(
        "ApplyFirmwareUpdate", (("?s", "shipment"),),
        add=("firmware_current(?s)",), delete=("sensor_validated(?s)", "firmware_outdated(?s)"),
        cost_usd=0.10, latency_s=30,
    ),
    ActionSchema(
        "ValidateColdChainSensor", (("?s", "shipment"),),
        neg_pre=("firmware_outdated(?s)",),
        add=("sensor_validated(?s)",), cost_usd=0.15, latency_s=12,
    ),
    ActionSchema(
        "ReserveBackupCarrier", (("?s", "shipment"), ("?c", "carrier")),
        pre=("carrier_available(?c)", "sensor_validated(?s)"),
        add=("carrier_reserved(?s)", "assigned(?s,?c)"), delete=("carrier_available(?c)",),
        cost_usd=2.00, latency_s=40,
        cost_by_object={"examplecarrier_alpine": 6.00, "examplecarrier_north": 2.50, "examplecarrier_rhine": 0.0},
        latency_by_object={"examplecarrier_alpine": 0.0, "examplecarrier_north": 30.0, "examplecarrier_rhine": 120.0},
    ),
    ActionSchema(
        "LockDockSlot", (("?s", "shipment"), ("?d", "dock")),
        pre=("dock_free(?d)",), add=("dock_locked(?s)", "at_dock(?s,?d)"),
        delete=("dock_free(?d)",), cost_usd=0.05, latency_s=5,
        cost_by_object={"dock_b": 0.20}, latency_by_object={"dock_b": 0.0, "dock_a": 20.0},
    ),
    ActionSchema(
        "NotifyWarehouse", (("?s", "shipment"),),
        pre=("dock_locked(?s)", "carrier_reserved(?s)"), add=("warehouse_notified(?s)",),
        cost_usd=0.02, latency_s=3,
    ),
    ActionSchema(
        "DispatchShipment", (("?s", "shipment"),),
        pre=("customs_cleared(?s)", "carrier_reserved(?s)", "dock_locked(?s)", "sensor_validated(?s)"),
        neg_pre=("customs_hold(?s)",),
        add=("dispatched(?s)",), delete=("dock_locked(?s)",), cost_usd=0.50, latency_s=30,
    ),
    ActionSchema(
        "EscalateToComplianceOfficer", (("?s", "shipment"),),
        add=("compliance_review(?s)",), cost_usd=5.00, latency_s=600,
    ),
)  # fmt: skip

DEFAULT_CARRIERS: tuple[str, ...] = (
    "examplecarrier_alpine",
    "examplecarrier_north",
    "examplecarrier_rhine",
)

CARRIER_REGISTRY: dict[str, frozenset[str]] = {
    "examplecarrier_alpine": frozenset({"gdp", "adr", "live_telemetry"}),
    "examplecarrier_north": frozenset({"gdp"}),
    "examplecarrier_rhine": frozenset({"adr"}),
}
"""Certifications of the backup-carrier pool (planning-time registry)."""
DEFAULT_DOCKS: tuple[str, ...] = ("dock_a", "dock_b")


def eligible_carriers(required_certifications: Iterable[str] = ()) -> list[str]:
    """Backup carriers holding every required certification."""
    needed = set(required_certifications)
    return [c for c in DEFAULT_CARRIERS if needed <= CARRIER_REGISTRY[c]]


def logistics_objects(entity: str, carriers: Sequence[str] | None = None) -> dict[str, list[str]]:
    """Typed object universe for one shipment."""
    return {
        "shipment": [entity],
        "carrier": list(DEFAULT_CARRIERS if carriers is None else carriers),
        "dock": list(DEFAULT_DOCKS),
    }


def ground_logistics(
    entity: str, carriers: Sequence[str] | None = None
) -> tuple[GroundAction, ...]:
    """Ground every logistics schema for ``entity`` (optionally restricting carriers)."""
    objs = logistics_objects(entity, carriers)
    return tuple(a for schema in LOGISTICS_SCHEMAS for a in schema.ground(objs))


def default_initial_state(entity: str) -> State:
    """Resources available at the start of a typical exception-handling case."""
    return frozenset(
        {f"carrier_available({c})" for c in DEFAULT_CARRIERS}
        | {f"dock_free({d})" for d in DEFAULT_DOCKS}
        | {f"invoice_open({entity})", f"customs_value_editable({entity})"}
    )
