"""Hierarchical Task Network decomposition of enterprise workflows.

HTN encodes *how the business wants things done* (standard operating procedures)
rather than letting a planner - or an LLM - invent arbitrary tool sequences.
Decomposition is SHOP-style: ordered, with the world state simulated while
decomposing so every method precondition and primitive precondition is checked
against the state at that point. Backtracking covers method alternatives and
free parameter bindings (e.g. which backup carrier). A hard recursion-depth bound
guarantees termination even with recursive methods.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from orchestrator.planning.strips import GroundAction, State

_CALL_RE = re.compile(r"^([A-Za-z]+)\((.*)\)$")


@dataclass(frozen=True)
class Method:
    """One way of decomposing a compound task. Templates use ``?s`` for the entity."""

    name: str
    task: str
    subtasks: tuple[str, ...]
    pre: tuple[str, ...] = ()
    neg_pre: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompoundTask:
    """Compound task with its business-level goal atoms."""

    name: str
    goal: tuple[str, ...]
    description: str


class HTNError(RuntimeError):
    """No decomposition exists (or the depth bound was hit)."""


@dataclass
class HTNResult:
    """Primitive plan plus decomposition trace for the audit log."""

    task: str
    plan: list[GroundAction]
    trace: list[str]
    goal: frozenset[str]

    @property
    def cost(self) -> float:
        """Sum of USD costs."""
        return sum(a.cost_usd for a in self.plan)


def _bind(template: str, entity: str) -> str:
    return template.replace("?s", entity)


class HTNPlanner:
    """Ordered task decomposition with state simulation and backtracking."""

    def __init__(
        self,
        tasks: Mapping[str, CompoundTask],
        methods: Sequence[Method],
        actions: Sequence[GroundAction],
        max_depth: int = 12,
        latency_weight: float = 0.02,
    ) -> None:
        self.tasks = dict(tasks)
        self.methods: dict[str, list[Method]] = {}
        for m in methods:
            self.methods.setdefault(m.task, []).append(m)
        # Deterministic binding preference: cheapest weighted cost first.
        self.actions = sorted(actions, key=lambda a: (a.weighted_cost(latency_weight), a.name))
        self.max_depth = max_depth

    def goal_of(self, task: str, entity: str) -> frozenset[str]:
        """Business goal atoms of a compound task."""
        if task not in self.tasks:
            raise HTNError(f"unknown task {task!r}")
        return frozenset(_bind(g, entity) for g in self.tasks[task].goal)

    def decompose(self, task: str, entity: str, state: State) -> HTNResult:
        """Decompose ``task`` for ``entity`` starting in ``state``."""
        goal = self.goal_of(task, entity)
        for plan, trace, final in self._expand([task], entity, state, depth=0):
            if goal <= final:
                return HTNResult(task, plan, trace, goal)
        raise HTNError(f"no valid decomposition of {task} for {entity}")

    def _expand(
        self, agenda: list[str], entity: str, state: State, depth: int
    ) -> Iterator[tuple[list[GroundAction], list[str], State]]:
        if not agenda:
            yield [], [], state
            return
        if depth > self.max_depth:
            return
        head, rest = agenda[0], agenda[1:]
        if head in self.methods:
            for method in self.methods[head]:
                pre = {_bind(p, entity) for p in method.pre}
                neg = {_bind(p, entity) for p in method.neg_pre}
                if not pre <= state or neg & state:
                    continue
                label = "  " * depth + f"{head} -> {method.name}"
                for plan, trace, final in self._expand(
                    list(method.subtasks) + rest, entity, state, depth + 1
                ):
                    yield plan, [label, *trace], final
            return
        for action in self._primitive_candidates(head, entity):
            if not action.applicable(state):
                continue
            label = "  " * depth + f"primitive {action.name}"
            for plan, trace, final in self._expand(rest, entity, action.apply(state), depth):
                yield [action, *plan], [label, *trace], final

    def _primitive_candidates(self, template: str, entity: str) -> Iterator[GroundAction]:
        m = _CALL_RE.match(template)
        if not m:
            raise HTNError(f"task {template!r} is neither compound nor a primitive call")
        name, raw_args = m.group(1), [a.strip() for a in m.group(2).split(",")]
        args = [entity if a == "?s" else a for a in raw_args]
        for action in self.actions:
            am = _CALL_RE.match(action.name)
            if am is None or am.group(1) != name:
                continue
            act_args = am.group(2).split(",")
            if len(act_args) == len(args) and all(
                a.startswith("?") or a == b for a, b in zip(args, act_args, strict=True)
            ):
                yield action


# --------------------------------------------------------------------------- logistics SOPs

LOGISTICS_TASKS: dict[str, CompoundTask] = {
    t.name: t
    for t in (
        CompoundTask("ResolveCustomsHold", ("customs_cleared(?s)",),
                     "Obtain customs clearance for a shipment on hold."),
        CompoundTask("PrepareColdChain", ("sensor_validated(?s)",),
                     "Ensure the trailer temperature sensor is current and validated."),
        CompoundTask("UpdateAndValidateSensor", ("firmware_current(?s)", "sensor_validated(?s)"),
                     "Roll out sensor firmware and re-validate calibration."),
        CompoundTask("SecureCapacity", ("carrier_reserved(?s)", "dock_locked(?s)",
                                        "warehouse_notified(?s)"),
                     "Reserve carrier and dock, then notify the warehouse."),
        CompoundTask("RerouteColdChainShipment", ("dispatched(?s)", "warehouse_notified(?s)"),
                     "Reroute a temperature-controlled shipment via a backup carrier."),
        CompoundTask("SettleInvoiceDispute", ("credit_note_issued(?s)", "invoice_corrected(?s)"),
                     "Release customs hold, correct the invoice and post the credit note."),
        CompoundTask("EscalateCase", ("compliance_review(?s)",),
                     "Hand the case to the compliance officer."),
    )
}  # fmt: skip

LOGISTICS_METHODS: tuple[Method, ...] = (
    Method("already_cleared", "ResolveCustomsHold", (), pre=("customs_cleared(?s)",)),
    Method("file_clearance", "ResolveCustomsHold",
           ("FetchCustomsDocs(?s)", "FileCustomsClearance(?s)")),
    Method("firmware_then_validate", "PrepareColdChain",
           ("ApplyFirmwareUpdate(?s)", "ValidateColdChainSensor(?s)"),
           pre=("firmware_outdated(?s)",)),
    Method("validate_only", "PrepareColdChain", ("ValidateColdChainSensor(?s)",),
           neg_pre=("firmware_outdated(?s)",)),
    Method("update_validate", "UpdateAndValidateSensor",
           ("ApplyFirmwareUpdate(?s)", "ValidateColdChainSensor(?s)")),
    Method("reserve_lock_notify", "SecureCapacity",
           ("ReserveBackupCarrier(?s,?c)", "LockDockSlot(?s,?d)", "NotifyWarehouse(?s)")),
    Method("standard_reroute", "RerouteColdChainShipment",
           ("PrepareColdChain", "SecureCapacity", "ResolveCustomsHold", "DispatchShipment(?s)")),
    Method("release_correct_credit", "SettleInvoiceDispute",
           ("ReleaseCustomsHold(?s)", "CorrectInvoice(?s)", "IssueCreditNote(?s)")),
    Method("escalate", "EscalateCase", ("EscalateToComplianceOfficer(?s)",)),
)  # fmt: skip
