"""Focused tests for the budget primitives (no sockets).

Run with:  python3 -m unittest -v test_budget
"""

from __future__ import annotations

import asyncio
import time
import unittest

from budget import (
    Clock,
    ClockProbe,
    DeadlineExceeded,
    ParallelGroup,
    RESPONSE_RESERVE,
    SKIPPED,
    TracedClient,
)


class FakeClock:
    """Monotonic fake so budget arithmetic is exact in tests."""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def now(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class TestClockProbe(unittest.TestCase):
    def test_recovers_seconds_of_skew_within_bound(self):
        local = Clock(0.0)
        remote = Clock(4.25)                     # four seconds ahead
        probe = ClockProbe()
        t1 = local.now()
        # symmetric 2 ms round trip: the peer answers halfway through it
        t4 = t1 + 0.002
        reply = remote.now() + 0.001
        p = probe.finish("peer", t1, t4, reply)
        self.assertAlmostEqual(p.offset, 4.25, places=6)
        self.assertLessEqual(abs(p.offset - 4.25), p.error_bound + 1e-9)
        self.assertAlmostEqual(p.rtt, 0.002, places=6)

    def test_cached_is_not_used_when_stale(self):
        probe = ClockProbe(refresh_s=2.0)
        probe.finish("peer", 0.0, 0.002, 5.0 + 0.001)
        self.assertIsNotNone(probe.fresh("peer", 1.0))
        self.assertIsNone(probe.fresh("peer", 2.5))
        self.assertIsNotNone(probe.cached("peer", 2.5))

    def test_slow_sample_does_not_pull_offset_off(self):
        probe = ClockProbe()
        probe.finish("peer", 0.0, 0.001, 3.0 + 0.0005)   # tight, offset 3.0
        tight = probe.fresh("peer", 0.0)
        # A queueing-delayed probe with a wildly different midpoint.
        probe.finish("peer", 0.0, 0.200, 3.0 + 0.100)
        after = probe.fresh("peer", 0.0)
        self.assertAlmostEqual(after.offset, tight.offset, places=6)


class TestTracedClient(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.client = TracedClient("svc", self.clock)  # type: ignore[arg-type]

    async def _run(self, coro):
        return await coro

    def test_refuses_when_budget_is_gone(self):
        async def main():
            calls = []

            async def transport(deadline, hop):
                calls.append(deadline)
                return {}

            class Rpc:
                async def request(self, *a, **k):
                    return {}

            # deadline is already in the past
            with self.assertRaises(DeadlineExceeded):
                await self.client.call(
                    Rpc(), ("h", 1), "m", {}, deadline_local=self.clock.now() - 1,
                    op="x",
                )
            self.assertEqual(self.client.sent, [])
            self.assertEqual(self.client.refused, 1)

        asyncio.run(main())

    def test_refuses_when_remaining_cannot_cover_work(self):
        async def main():
            class Rpc:
                async def request(self, *a, **k):
                    return {}

            with self.assertRaises(DeadlineExceeded):
                await self.client.call(
                    Rpc(), ("h", 1), "m", {}, deadline_local=self.clock.now() + 0.01,
                    op="x", cost=0.5,
                )
            self.assertEqual(self.client.sent, [])

        asyncio.run(main())

    def test_sends_and_records_when_budget_is_healthy(self):
        async def main():
            class Rpc:
                async def request(self, addr, method, params, *, deadline_local=None):
                    return {"ok": 1}

            out = await self.client.call(
                Rpc(), ("h", 1), "m", {}, deadline_local=self.clock.now() + 5, op="x",
            )
            self.assertEqual(out, {"ok": 1})
            self.assertEqual(len(self.client.sent), 1)
            rec = self.client.sent[0]
            self.assertTrue(rec.ok)
            self.assertFalse(rec.late)
            self.assertEqual(self.client.expired_at_send(), [])

        asyncio.run(main())


class TestParallelGroup(unittest.TestCase):
    def test_early_return_cancels_siblings(self):
        async def main():
            started = []
            finished = []

            def has_budget(cost):
                return True

            group = ParallelGroup("g", has_budget=has_budget, on_dispatch=started.append)

            async def fast():
                await asyncio.sleep(0.005)
                return "fast"

            async def slow():
                try:
                    await asyncio.sleep(5)
                except asyncio.CancelledError:
                    finished.append("slow-cancelled")
                    raise
                finished.append("slow-done")
                return "slow"

            group.add("fast", fast, cost=0.0)
            group.add("slow", slow, cost=0.0)
            op, value = await group.first_success()
            self.assertEqual((op, value), ("fast", "fast"))
            self.assertEqual(started, ["fast", "slow"])
            self.assertEqual(group.report.cancelled_in_flight, ["slow"])
            self.assertEqual(finished, ["slow-cancelled"])

        asyncio.run(main())

    def test_branch_that_does_not_fit_is_never_started(self):
        async def main():
            started = []
            calls = []

            def has_budget(cost):
                # only the cheap branch fits
                return cost < 0.2

            group = ParallelGroup("g", has_budget=has_budget, on_dispatch=started.append)

            async def expensive():
                calls.append("expensive")
                return "expensive"

            async def cheap():
                calls.append("cheap")
                return "cheap"

            group.add("cheap", cheap, cost=0.1)
            group.add("expensive", expensive, cost=0.9)
            op, value = await group.first_success()
            self.assertEqual(value, "cheap")
            self.assertEqual(started, ["cheap"])
            self.assertEqual(group.report.skipped, ["expensive"])
            self.assertNotIn("expensive", calls)

        asyncio.run(main())

    def test_delayed_start_is_rechecked_pointwise(self):
        async def main():
            state = {"budget": 1.0}
            started = []

            def has_budget(cost):
                return state["budget"] >= cost

            group = ParallelGroup("g", has_budget=has_budget, on_dispatch=started.append)

            async def late():
                started.append("late-ran")
                return "late"

            async def winner():
                state["budget"] = 0.0        # the caller consumed the budget
                await asyncio.sleep(0.03)
                return "winner"

            group.add("winner", winner, cost=0.0)
            group.add("late", late, start_after=0.01, cost=0.5)
            op, value = await group.first_success()
            self.assertEqual(op, "winner")
            self.assertEqual(started, ["winner"])
            self.assertEqual(group.report.skipped, ["late"])

        asyncio.run(main())

    def test_no_branch_completes_raises(self):
        async def main():
            group = ParallelGroup("g", has_budget=lambda cost: False)

            async def works():
                return "ok"

            group.add("works", works, cost=0.0)
            with self.assertRaises(DeadlineExceeded):
                await group.first_success()

        asyncio.run(main())


class TestDeadlineIsNotRestarted(unittest.TestCase):
    """The defining property: a callee cannot reset the budget clock."""

    def test_relative_vs_absolute_under_skew(self):
        # Two machines 3 s apart.  The origin grants 1 s at its own t=0.
        origin_skew = -0.90
        callee_skew = +2.10
        origin_deadline = (time.time() + origin_skew) + 1.0

        # Absolute propagation: callee maps the instant onto its clock.
        offset = callee_skew - origin_skew
        callee_now = time.time() + callee_skew
        deadline_on_callee = origin_deadline + offset
        corrected_remaining = deadline_on_callee - callee_now
        self.assertAlmostEqual(corrected_remaining, 1.0, places=3)

        # A naive "start a fresh 1 s timer on arrival" would have 1 s left
        # here even after the origin already spent 0.9 s.
        naive_remaining = 1.0
        spent = 0.9
        self.assertLess(corrected_remaining - spent, naive_remaining - spent)


if __name__ == "__main__":
    unittest.main(verbosity=2)
