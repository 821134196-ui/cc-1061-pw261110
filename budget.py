"""Pointwise delivery of a request time budget across services.

The origin of a request is the only authority for "how much time is left".
It converts the caller's *relative* time limit into one absolute instant on
its own clock and never lets a downstream re-start the clock:

    deadline_origin = origin_clock.now() + relative_limit

Every hop carries ``(deadline, origin)``.  A service that receives it maps the
origin instant onto its own clock with a *measured* offset, not an assumed
synchronisation:

    offset(origin) = origin_clock - local_clock      (NTP-style probe)
    remaining      = deadline - (local_clock.now() + offset)

The probe error is ``rtt/2`` (Cristian), so seconds of skew disappear into a
sub-millisecond offset; only the round trip remains as uncertainty.  Clock
skew alone therefore never causes a blanket rejection.

A forwarding proxy that queues a request charges the queueing time to the
budget automatically: the deadline is absolute, so by the time the proxy (and
then the callee) looks at its own clock, the queue delay has already been
subtracted.  If the budget is gone the proxy refuses to forward at all.

Nothing is dispatched pointwise-expired: ``TracedClient`` refuses, and
``ParallelGroup`` skips a branch whose cost no longer fits.  Every call that
did reach the wire is recorded in ``TracedClient.sent`` so tests can compare
the intended plan with the calls that were actually made.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional, Sequence

# Time kept back for the response journey home.  A call is not started unless
# more than this remains after the work it needs.
RESPONSE_RESERVE = 0.010

# Offsets are re-probed after this long; clock skew drifts far slower than a
# request budget.
CLOCK_REFRESH_S = 2.0

SKIPPED = object()   # branch declined to start (budget or early return)


class DeadlineExceeded(Exception):
    """The origin's budget is exhausted (or so nearly that work is useless)."""


class QueueTimeout(DeadlineExceeded):
    """A proxy waited in admission past the deadline and did not forward."""


class RemoteError(Exception):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


class ServiceError(Exception):
    """Raised by a handler; the RPC layer turns it into an error reply."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------
# Clocks and offsets
# --------------------------------------------------------------------------


class Clock:
    """A machine clock that may be skewed by seconds relative to others."""

    def __init__(self, skew: float = 0.0) -> None:
        self.skew = skew

    def now(self) -> float:
        return time.time() + self.skew


@dataclass(frozen=True)
class Probe:
    offset: float        # remote_clock - local_clock
    rtt: float
    error_bound: float   # <= rtt/2


class _ProbeState:
    __slots__ = ("offset", "rtt", "error", "at")

    def __init__(self) -> None:
        self.offset = 0.0
        self.rtt = float("inf")
        self.error = 0.0
        self.at = float("-inf")


class ClockProbe:
    """Cached, measured offsets between this clock and its peers.

    ``begin()``/``finish()`` bracket one probe round trip.  The tightest round
    trip wins; a slower sample is averaged in only when it agrees with the
    tight one, because asymmetric queueing otherwise biases the offset.
    """

    def __init__(self, refresh_s: float = CLOCK_REFRESH_S) -> None:
        self.refresh_s = refresh_s
        self._states: dict[str, _ProbeState] = {}

    def _state(self, peer: str) -> _ProbeState:
        st = self._states.get(peer)
        if st is None:
            st = _ProbeState()
            self._states[peer] = st
        return st

    @staticmethod
    def begin(clock: Clock) -> float:
        return clock.now()

    def finish(self, peer: str, sent: float, recv: float, reply: float) -> Probe:
        st = self._state(peer)
        rtt = max(0.0, recv - sent)
        offset = reply - (sent + recv) / 2.0
        if rtt <= st.rtt:
            st.offset, st.rtt, st.error = offset, rtt, rtt / 2.0
        elif abs(offset - st.offset) <= st.rtt / 2.0:
            st.offset = 0.5 * (st.offset + offset)
        st.at = recv
        return Probe(st.offset, st.rtt, st.error)

    def cached(self, peer: str, now: float) -> Optional[Probe]:
        st = self._states.get(peer)
        if st is None or st.at == float("-inf"):
            return None
        return Probe(st.offset, st.rtt, st.error)

    def fresh(self, peer: str, now: float) -> Optional[Probe]:
        st = self._states.get(peer)
        if st is None or st.at == float("-inf") or now - st.at > self.refresh_s:
            return None
        return Probe(st.offset, st.rtt, st.error)

    def truth(self) -> dict[str, float]:
        return {p: s.offset for p, s in self._states.items() if s.at != float("-inf")}


# --------------------------------------------------------------------------
# Call bookkeeping
# --------------------------------------------------------------------------


@dataclass
class SentCall:
    service: str
    target: str
    method: str
    op: str
    sent_at: float             # local clock
    deadline_local: float      # origin deadline projected on local clock
    done_at: Optional[float] = None
    ok: bool = False
    cancelled: bool = False
    error_code: Optional[str] = None
    late: bool = False

    @property
    def unusable_at_send(self) -> bool:
        """True if it was pointwise expired when it hit the wire (must be 0)."""
        return self.deadline_local - self.sent_at <= RESPONSE_RESERVE

    @property
    def duration(self) -> float:
        return (self.done_at if self.done_at is not None else self.sent_at) - self.sent_at


class TracedClient:
    """Makes RPC calls under a budget and records every call that was sent.

    The pointwise check happens immediately before the dial.  If the budget is
    gone, nothing is sent and ``refused`` is incremented: this is where an
    implementation that "just propagates a duration" would leak expired work.
    """

    def __init__(self, service: str, clock: Clock, *, reserve: float = RESPONSE_RESERVE) -> None:
        self.service = service
        self.clock = clock
        self.reserve = reserve
        self.sent: list[SentCall] = []
        self.refused = 0
        self.responses = 0

    def remaining(self, deadline_local: float) -> float:
        return deadline_local - self.clock.now()

    def usable(self, deadline_local: float, cost: float = 0.0) -> bool:
        return self.remaining(deadline_local) > cost + self.reserve

    async def call(
        self,
        rpc: "RpcClient",
        addr: tuple[str, int],
        method: str,
        params: dict,
        *,
        deadline_local: float,
        op: str,
        cost: float = 0.0,
    ) -> dict:
        if not self.usable(deadline_local, cost):
            self.refused += 1
            raise DeadlineExceeded(
                f"{self.service}: refusing {op} -> {addr[0]}:{addr[1]} "
                f"(needs {cost:.3f}s, remaining {self.remaining(deadline_local):.4f}s)"
            )
        rec = SentCall(
            service=self.service,
            target=f"{addr[0]}:{addr[1]}",
            method=method,
            op=op,
            sent_at=self.clock.now(),
            deadline_local=deadline_local,
        )
        self.sent.append(rec)
        try:
            reply = await rpc.request(addr, method, params, deadline_local=deadline_local)
            rec.ok = True
            rec.done_at = self.clock.now()
            rec.late = rec.done_at > deadline_local
            self.responses += 1
            return reply
        except asyncio.CancelledError:
            rec.cancelled = True
            raise
        except RemoteError as exc:
            rec.error_code = exc.code
            raise
        except BaseException:
            rec.error_code = "transport"
            raise
        finally:
            if rec.done_at is None:
                rec.done_at = self.clock.now()

    # -- reporting ---------------------------------------------------------

    def by_op(self, op: str) -> list[SentCall]:
        return [c for c in self.sent if c.op == op]

    def late_responses(self) -> list[SentCall]:
        return [c for c in self.sent if c.late]

    def expired_at_send(self) -> list[SentCall]:
        return [c for c in self.sent if c.unusable_at_send]


# --------------------------------------------------------------------------
# Parallel groups
# --------------------------------------------------------------------------


@dataclass
class GroupReport:
    started: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    cancelled_before_start: list[str] = field(default_factory=list)
    cancelled_in_flight: list[str] = field(default_factory=list)
    errors: dict[str, BaseException] = field(default_factory=dict)
    winner: Optional[str] = None


class ParallelGroup:
    """Sibling branches sharing one absolute deadline.

    Each branch may be given a ``start_after`` delay and the ``cost`` of the
    work it will request.  At the moment it would start, the group checks the
    budget pointwise; a branch whose work no longer fits is skipped and never
    sends.  The first success wins and every other branch is cancelled, so an
    early return does not leave stale work running.
    """

    def __init__(
        self,
        name: str,
        *,
        has_budget: Callable[[float], bool],
        on_dispatch: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.name = name
        self.has_budget = has_budget
        self.on_dispatch = on_dispatch
        self._tasks: list[asyncio.Task] = []
        self._ops: list[str] = []
        self._delays: dict[str, float] = {}
        self._started: set[str] = set()
        self.report = GroupReport()

    def add(
        self,
        op: str,
        factory: Callable[[], Awaitable[object]],
        *,
        start_after: float = 0.0,
        cost: float = 0.0,
    ) -> "ParallelGroup":
        self._ops.append(op)
        self._delays[op] = start_after
        self._tasks.append(asyncio.ensure_future(self._run(op, factory, start_after, cost)))
        return self

    async def _run(self, op: str, factory, start_after: float, cost: float):
        if start_after > 0:
            await asyncio.sleep(start_after)
        if not self.has_budget(cost):
            self.report.skipped.append(op)
            return SKIPPED
        self._started.add(op)
        self.report.started.append(op)
        if self.on_dispatch:
            self.on_dispatch(op)
        return (op, await factory())

    async def first_success(self) -> tuple[str, object]:
        pending = set(self._tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task.cancelled():
                    continue
                exc = task.exception()
                if exc is not None:
                    self.report.errors[self._op_of(task)] = exc
                    continue
                result = task.result()
                if result is SKIPPED:
                    continue
                op, value = result
                self.report.winner = op
                self._cancel(pending, in_flight=True)
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                return op, value
        if pending:
            self._cancel(pending, in_flight=False)
            await asyncio.gather(*pending, return_exceptions=True)
        raise DeadlineExceeded(f"{self.name}: no branch completed within the budget")

    def _cancel(self, pending: set[asyncio.Task], *, in_flight: bool) -> None:
        for task in pending:
            op = self._op_of(task)
            if op in self._started:
                self.report.cancelled_in_flight.append(op)
            else:
                self.report.cancelled_before_start.append(op)
            task.cancel()

    def _op_of(self, task: asyncio.Task) -> str:
        try:
            return self._ops[self._tasks.index(task)]
        except ValueError:
            return "?"


# --------------------------------------------------------------------------
# Wire helpers
# --------------------------------------------------------------------------


def budget_params(deadline: float, origin: str, **extra) -> dict:
    params = {"deadline": deadline, "origin": origin}
    params.update(extra)
    return params
