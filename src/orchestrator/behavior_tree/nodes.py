"""Behavior-tree primitives for LLM orchestration.

Why a behavior tree instead of a linear chain: every node returns an explicit
``SUCCESS`` / ``FAILURE`` / ``RUNNING`` status, so fallbacks (``Selector``),
guarded execution (``Guard``), bounded retries (``Retry``) and human-in-the-loop
hand-off (``HITLEscalation`` returning ``RUNNING``) are first-class, composable
and visible in the audit trace - instead of being buried in ``try/except`` blocks.

Nodes are generic over a blackboard type that exposes a ``trace`` list; every tick
is recorded with status and duration.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import abc as cabc
from collections.abc import Callable
from enum import Enum
from typing import Generic, Protocol, TypeVar

from orchestrator.core.schemas import NodeTrace


class Status(Enum):
    """Tick result."""

    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


class TracedBlackboard(Protocol):
    """Minimal blackboard contract: somewhere to record node ticks."""

    trace: list[NodeTrace]


B = TypeVar("B", bound=TracedBlackboard)


class Node(ABC, Generic[B]):
    """Base node: ``tick`` wraps ``_tick`` with tracing."""

    def __init__(self, name: str) -> None:
        self.name = name

    def tick(self, bb: B) -> Status:
        """Run one tick and record it on the blackboard."""
        started = time.perf_counter()
        status = self._tick(bb)
        bb.trace.append(
            NodeTrace(
                node=f"{type(self).__name__}:{self.name}",
                status=status.value,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        )
        return status

    @abstractmethod
    def _tick(self, bb: B) -> Status:
        """Node logic."""


class Sequence(Node[B]):
    """Run children in order; stop at the first non-SUCCESS (AND semantics)."""

    def __init__(self, name: str, children: cabc.Sequence[Node[B]]) -> None:
        super().__init__(name)
        self.children = list(children)

    def _tick(self, bb: B) -> Status:
        for child in self.children:
            status = child.tick(bb)
            if status is not Status.SUCCESS:
                return status
        return Status.SUCCESS


class Selector(Node[B]):
    """Fallback: try children in order; stop at the first non-FAILURE (OR semantics)."""

    def __init__(self, name: str, children: cabc.Sequence[Node[B]]) -> None:
        super().__init__(name)
        self.children = list(children)

    def _tick(self, bb: B) -> Status:
        for child in self.children:
            status = child.tick(bb)
            if status is not Status.FAILURE:
                return status
        return Status.FAILURE


class Condition(Node[B]):
    """Leaf predicate: SUCCESS if ``predicate(bb)`` else FAILURE. Must be side-effect free."""

    def __init__(self, name: str, predicate: Callable[[B], bool]) -> None:
        super().__init__(name)
        self.predicate = predicate

    def _tick(self, bb: B) -> Status:
        return Status.SUCCESS if self.predicate(bb) else Status.FAILURE


class Action(Node[B]):
    """Leaf that performs work and reports a status."""

    def __init__(self, name: str, fn: Callable[[B], Status]) -> None:
        super().__init__(name)
        self.fn = fn

    def _tick(self, bb: B) -> Status:
        return self.fn(bb)


class Guard(Node[B]):
    """Run ``child`` only if ``predicate`` holds (precondition gate for unsafe actions)."""

    def __init__(self, name: str, predicate: Callable[[B], bool], child: Node[B]) -> None:
        super().__init__(name)
        self.predicate = predicate
        self.child = child

    def _tick(self, bb: B) -> Status:
        if not self.predicate(bb):
            return Status.FAILURE
        return self.child.tick(bb)


class Retry(Node[B]):
    """Re-tick ``child`` on FAILURE up to ``max_attempts`` times; ``on_retry`` may adapt state."""

    def __init__(
        self,
        name: str,
        child: Node[B],
        max_attempts: int,
        on_retry: Callable[[B, int], None] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        super().__init__(name)
        self.child = child
        self.max_attempts = max_attempts
        self.on_retry = on_retry

    def _tick(self, bb: B) -> Status:
        status = Status.FAILURE
        for attempt in range(self.max_attempts):
            if attempt > 0 and self.on_retry is not None:
                self.on_retry(bb, attempt)
            status = self.child.tick(bb)
            if status is not Status.FAILURE:
                return status
        return status


class HITLEscalation(Node[B]):
    """Hand the case to a human reviewer and return RUNNING (awaiting decision).

    ``record(bb, reason)`` persists the escalation (ticket, audit entry). Returning
    RUNNING - not SUCCESS - guarantees that a parent ``Sequence`` halts and no
    downstream action executes until a human resumes the tree.
    """

    def __init__(
        self,
        name: str,
        reason: Callable[[B], str],
        record: Callable[[B, str], None],
    ) -> None:
        super().__init__(name)
        self.reason = reason
        self.record = record

    def _tick(self, bb: B) -> Status:
        self.record(bb, self.reason(bb))
        return Status.RUNNING
