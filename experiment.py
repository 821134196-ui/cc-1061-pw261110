"""Run the cross-service budget experiment and verify pointwise delivery.

Scenarios (all against local RPC servers, clocks skewed by seconds):

A. ``request``: entry gives a relative limit.  The API does a serial hop, then
   a parallel fan-out whose fast branch returns early (the slow branch is
   already forwarded and is cancelled in flight), then a call to a proxy whose
   admission queue eats exactly the rest of the budget (queue timeout, no
   forward), then a follow-up call that must be refused locally.
B. ``cancel``: the client cancels an already-forwarded request; cancellation
   propagates through the proxy to the backend and the backend stops working.

The report compares intended work with the calls actually put on the wire.
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass, field

from budget import DeadlineExceeded, RESPONSE_RESERVE, TracedClient
from budget import Clock
from rpc import Context, RpcServer, ServiceError
from services import SKEWS, Simulation


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(name, ok, detail))

    def say(self, line: str = "") -> None:
        self.lines.append(line)

    def render(self) -> str:
        out = list(self.lines)
        out.append("")
        out.append("checks")
        out.append("------")
        for c in self.checks:
            out.append(f"  [{'PASS' if c.ok else 'FAIL'}] {c.name}"
                       + (f"  -- {c.detail}" if c.detail else ""))
        failed = [c for c in self.checks if not c.ok]
        out.append("")
        out.append(f"{len(self.checks) - len(failed)}/{len(self.checks)} checks passed")
        return "\n".join(out)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


REQUEST_BUDGET = 1.0


async def scenario_request(sim: Simulation, report: Report) -> dict:
    assert sim.front is not None
    front = TracedClient("front", sim.clocks["front"])
    origin_deadline = sim.clocks["front"].now() + REQUEST_BUDGET
    api_addr = sim.servers["api"].addr

    t0 = sim.clocks["front"].now()
    reply = await front.call(
        sim.front, api_addr, "request",
        {"budget": REQUEST_BUDGET},
        deadline_local=origin_deadline, op="request",
    )
    elapsed = sim.clocks["front"].now() - t0
    report.say(f"scenario A: budget={REQUEST_BUDGET:.2f}s elapsed={elapsed:.3f}s")
    return {
        "front": front,
        "origin_deadline": origin_deadline,
        "reply": reply,
        "elapsed": elapsed,
    }


async def scenario_cancel(sim: Simulation, report: Report) -> dict:
    assert sim.front is not None
    front = TracedClient("front", sim.clocks["front"])
    origin_deadline = sim.clocks["front"].now() + 1.0
    api_addr = sim.servers["api"].addr

    task = asyncio.ensure_future(front.call(
        sim.front, api_addr, "cancellable", {"sleep": 0.50},
        deadline_local=origin_deadline, op="cancellable",
    ))
    await asyncio.sleep(0.15)          # the downstream call is on the wire
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        report.say("scenario B: client cancelled a forwarded request after 0.15s")
    # Give the cancellation time to travel back through the proxy.
    await asyncio.sleep(0.20)
    return {"front": front, "task": task, "origin_deadline": origin_deadline}


def check_skew_handling(sim: Simulation, report: Report) -> None:
    report.say("")
    report.say("clock offsets (measured vs truth), error bound <= rtt/2")
    assert sim.front is not None
    for peer in ("api", "search", "shard-fast", "proxy", "shard-slow"):
        addr = sim.servers[peer].addr
        key = sim.front._key(addr)
        measured = sim.front.probe.cached(key, sim.front.clock.now())
        true_off = sim.clocks[peer].skew - sim.clocks["front"].skew
        if measured is None:
            report.check(f"offset front -> {peer} measured", False, "no probe")
            continue
        err = abs(measured.offset - true_off)
        report.say(
            f"  front -> {peer:10s} true={true_off:+.4f}s measured={measured.offset:+.4f}s "
            f"err={err * 1e3:.3f}ms bound={measured.error_bound * 1e3:.3f}ms"
        )
        report.check(
            f"offset front -> {peer} within probe bound",
            err <= measured.error_bound + 1e-6,
            f"err={err * 1e3:.3f}ms bound={measured.error_bound * 1e3:.3f}ms",
        )
        report.check(
            f"skew front -> {peer} is large (not assumed zero)",
            abs(true_off) > 1.0,
            f"{true_off:+.2f}s",
        )


def check_no_restart(sim: Simulation, deadlines: list[float],
                     origins: dict[str, float], report: Report) -> None:
    report.say("")
    report.say("each hop sees the origin instant, not a fresh relative budget")
    worst = 0.0
    seen = 0
    for name, srv in sim.servers.items():
        for rec in srv.received:
            if rec.deadline is None:
                continue
            # Recover the origin instant from the local clock on the wire.
            origin_instant = rec.deadline - origins[name]
            delta = min(abs(origin_instant - d) for d in deadlines)
            worst = max(worst, delta)
            seen += 1
    report.check(
        "absolute deadline preserved across every hop",
        seen > 0 and worst < 0.01,
        f"{seen} calls, worst deviation {worst * 1e3:.2f}ms",
    )


def check_branch_accounting(sim: Simulation, report: Report) -> None:
    report.say("")
    report.say("scenario A: parallel branch and proxy accounting")
    search_srv = sim.servers["search"]
    search_calls = [r for r in search_srv.received if r.method == "search"]
    if search_calls:
        extra = search_calls[0].extra
        report.say(f"  search dispatched={extra.get('dispatched')} "
                   f"winner={extra.get('winner')} "
                   f"cancelled_in_flight={extra.get('cancelled_in_flight')}")
        report.check("early return came from the fast branch",
                     extra.get("winner") == "fast")
        report.check("slow branch was started, then cancelled in flight",
                     extra.get("cancelled_in_flight") == ["slow"])
        report.check("no branch skipped for lack of budget on this request",
                     extra.get("skipped") == [])
    else:
        report.check("search was called", False)

    slow_calls = [r for r in sim.servers["shard-slow"].received]
    cancelled_slow = [r for r in slow_calls if r.cancelled]
    report.say(f"  shard-slow received={len(slow_calls)} cancelled={len(cancelled_slow)}")
    report.check(
        "cancel reached the backend behind the proxy (already-forwarded call)",
        len(cancelled_slow) >= 1,
        f"{len(cancelled_slow)} cancelled backend call(s)",
    )

    proxy_calls = [r for r in sim.servers["proxy"].received if r.method == "forward"]
    queued = [r for r in proxy_calls if r.extra.get("queue_s", 0) > 0]
    report.say(f"  proxy forward requests={len(proxy_calls)} queued={len(queued)}")
    report.check("proxy queued request existed", len(queued) == 1)
    if queued:
        q = queued[0]
        report.say(f"  proxy after queue: remaining={q.extra.get('after_queue'):.4f}s "
                   f"forwarded={q.extra.get('forwarded')} code={q.error_code}")
        report.check("downstream queue timeout", q.error_code == "queue_timeout")
        report.check("queued request was not forwarded",
                     q.extra.get("forwarded") is False)

    api_trace = sim.traces["api"]
    report.say(f"  api sent={[(c.op, c.ok, c.cancelled) for c in api_trace.sent]} "
               f"refused={api_trace.refused}")
    report.check("follow-up call after queue timeout refused locally",
                 api_trace.refused >= 1 and not api_trace.by_op("too-late"))
    report.check("no api call was sent from an exhausted budget",
                 api_trace.expired_at_send() == [])


def check_no_wasted_work(sim: Simulation, report: Report) -> None:
    report.say("")
    report.say("work actually spent")
    completed = 0
    overran = []
    for name in ("shard-fast", "shard-slow"):
        calls = sim.servers[name].received
        for rec in calls:
            if rec.ok:
                completed += 1
                if rec.done is not None and rec.deadline is not None and rec.done > rec.deadline:
                    overran.append((name, rec.done - rec.deadline))
        report.say(f"  {name}: received={len(calls)} "
                   f"completed={len([r for r in calls if r.ok])} "
                   f"cancelled={len([r for r in calls if r.cancelled])}")
    proxy_fwd = sim.traces["proxy"].sent
    report.say(f"  proxy forwarded={len(proxy_fwd)} "
               f"cancelled={len([c for c in proxy_fwd if c.cancelled])}")
    late = []
    for name, trace in sim.traces.items():
        late += [(name, c.op) for c in trace.late_responses()]
    report.check("no response was delivered after the origin deadline", late == [], str(late))
    report.check(
        "every forwarded call was either completed, cancelled, or rejected",
        all(c.ok or c.cancelled or c.error_code == "deadline" for c in proxy_fwd),
        str([(c.op, c.ok, c.cancelled, c.error_code) for c in proxy_fwd]),
    )
    # Only the two pointwise-useful calls (serial hop, fast branch) may
    # complete; everything else was cancelled or never forwarded.
    report.check(
        "no expired work ran to completion",
        completed == 2 and overran == [],
        f"completed backend calls={completed} overran={overran} "
        f"(expected serial + fast only)",
    )


async def main() -> int:
    report = Report()
    sim = await Simulation.boot()
    try:
        await sim.warm()
        check_skew_handling(sim, report)
        a = await scenario_request(sim, report)
        b = await scenario_cancel(sim, report)
        check_no_restart(
            sim,
            [a["origin_deadline"], b["origin_deadline"]],
            {name: skew - SKEWS["front"] for name, skew in SKEWS.items()},
            report,
        )
        check_branch_accounting(sim, report)
        check_no_wasted_work(sim, report)

        report.say("")
        report.say("scenario B: cancellation")
        front_cancel = b["front"].sent
        report.check("client call recorded as cancelled in flight",
                     len(front_cancel) == 1 and front_cancel[0].cancelled,
                     str([(c.op, c.cancelled) for c in front_cancel]))
        api_calls = [r for r in sim.servers["api"].received if r.method == "cancellable"]
        report.check("api handler cancelled", bool(api_calls) and api_calls[0].cancelled,
                     str([(r.method, r.cancelled) for r in api_calls]))
        slow = [r for r in sim.servers["shard-slow"].received
                if r.method == "work"]
        report.say(f"  shard-slow work calls={len(slow)} "
                   f"cancelled={len([r for r in slow if r.cancelled])}")
        report.check("cancellation stopped downstream work",
                     bool(slow) and all(r.cancelled or r.ok for r in slow))

        # No service may have *started* work after the deadline it was given.
        post = []
        for name, srv in sim.servers.items():
            for rec in srv.received:
                if rec.deadline is not None and rec.at > rec.deadline:
                    post.append((name, rec.method, rec.at - rec.deadline))
        report.check("no service started work after its deadline",
                     post == [], str([(n, m, round(d, 3)) for n, m, d in post]))
        report.say(f"  (now - scenario A deadline = "
                   f"{sim.clocks['front'].now() - a['origin_deadline']:+.3f}s)")
    finally:
        await sim.shutdown()

    text = report.render()
    print(text)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
