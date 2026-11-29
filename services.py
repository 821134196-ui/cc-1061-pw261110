"""A local multi-service simulation used by the experiment and the tests.

Two "machines" with seconds of clock skew, a forwarding proxy with an
admission queue, and a front orchestrator that runs serial and parallel steps.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional

from budget import (
    Clock,
    DeadlineExceeded,
    ParallelGroup,
    RESPONSE_RESERVE,
    RemoteError,
    TracedClient,
)
from rpc import Context, RpcClient, RpcServer, make_proxy


# Skews are deliberately large: the design must tolerate seconds of drift.
SKEWS = {
    "front": -0.90,
    "api": +3.40,
    "search": -2.60,
    "shard-fast": +0.70,
    "shard-slow": +7.75,
    "proxy": +2.20,
}


@dataclass
class Simulation:
    clocks: dict[str, Clock] = field(default_factory=dict)
    servers: dict[str, RpcServer] = field(default_factory=dict)
    clients: dict[str, RpcClient] = field(default_factory=dict)
    traces: dict[str, TracedClient] = field(default_factory=dict)
    front: Optional[RpcClient] = None

    @classmethod
    async def boot(cls) -> "Simulation":
        sim = cls()
        for name, skew in SKEWS.items():
            sim.clocks[name] = Clock(skew)

        # ---- backend shards -------------------------------------------
        for name in ("shard-fast", "shard-slow"):
            sim.servers[name] = RpcServer(name, sim.clocks[name], _work_handler)
            await sim.servers[name].start()
            sim.clients[name] = RpcClient(name, sim.clocks[name])

        # ---- proxy in front of the slow shard -------------------------
        proxy_rpc = RpcClient("proxy", sim.clocks["proxy"])
        handler, forwarder = make_proxy(
            "proxy", sim.clocks["proxy"], proxy_rpc, sim.servers["shard-slow"].addr
        )
        sim.servers["proxy"] = RpcServer("proxy", sim.clocks["proxy"], handler)
        await sim.servers["proxy"].start()
        sim.clients["proxy"] = proxy_rpc
        sim.traces["proxy"] = forwarder

        # ---- search: parallel fan-out over the two shards -------------
        search_rpc = RpcClient("search", sim.clocks["search"])
        search_client = TracedClient("search", sim.clocks["search"])
        sim.clients["search"] = search_rpc
        sim.traces["search"] = search_client

        async def search_handler(ctx: Context) -> object:
            started: list[str] = []

            def on_dispatch(op: str) -> None:
                started.append(op)

            group = ParallelGroup(
                "search-fanout",
                has_budget=lambda cost: search_client.usable(ctx.deadline, cost),
                on_dispatch=on_dispatch,
            )
            group.add(
                "fast",
                lambda: search_client.call(
                    search_rpc, sim.servers["shard-fast"].addr, "work",
                    {"sleep": 0.03, "tag": "fast"},
                    deadline_local=ctx.deadline, op="fast",
                ),
                cost=0.03,
            )
            group.add(
                "slow",
                lambda: search_client.call(
                    search_rpc, sim.servers["proxy"].addr, "forward",
                    {"sleep": ctx.params.get("slow_sleep", 0.60), "tag": "slow",
                     "queue_s": 0.0},
                    deadline_local=ctx.deadline, op="slow",
                ),
                cost=0.05,
            )
            op, value = await group.first_success()
            ctx.mark(
                dispatched=list(started),
                winner=op,
                cancelled_in_flight=list(group.report.cancelled_in_flight),
                skipped=list(group.report.skipped),
            )
            return {"winner": op, "value": value}

        sim.servers["search"] = RpcServer("search", sim.clocks["search"], search_handler)
        await sim.servers["search"].start()

        # ---- api: serial hop, fan-out, queued proxy, late refusal ------
        api_rpc = RpcClient("api", sim.clocks["api"])
        api_client = TracedClient("api", sim.clocks["api"])
        sim.clients["api"] = api_rpc
        sim.traces["api"] = api_client
        server_ref: dict[str, RpcServer] = {}

        async def api_handler(ctx: Context) -> object:
            steps: list[dict] = []
            if ctx.method == "cancellable":
                # One long forwarded call the client may cancel.  Keep the
                # deadline: cancellation must propagate through the proxy.
                return await api_client.call(
                    api_rpc, sim.servers["proxy"].addr, "forward",
                    {"queue_s": 0.0, "sleep": 0.50, "tag": "cancellable"},
                    deadline_local=ctx.deadline, op="cancellable-forward",
                )

            # 1. serial hop: a healthy call between skewed clocks
            v = await api_client.call(
                api_rpc, sim.servers["shard-fast"].addr, "work",
                {"sleep": 0.03, "tag": "serial"},
                deadline_local=ctx.deadline, op="serial",
            )
            steps.append({"step": "serial", "ok": True, "service": v["service"]})

            # 2. parallel fan-out with an early return
            v = await api_client.call(
                api_rpc, sim.servers["search"].addr, "search",
                {"slow_sleep": 0.60},
                deadline_local=ctx.deadline, op="fanout",
            )
            steps.append({"step": "fanout", "ok": True, "winner": v["winner"]})

            # 3. a proxy that queues past the deadline: must not forward
            try:
                await api_client.call(
                    api_rpc, sim.servers["proxy"].addr, "forward",
                    {"queue_s": 1.30, "sleep": 0.01, "tag": "queued"},
                    deadline_local=ctx.deadline, op="queued",
                )
                steps.append({"step": "queued", "ok": True})
            except RemoteError as exc:
                steps.append({"step": "queued", "ok": False, "code": exc.code})

            # 4. budget is gone: a further step must not leave this process
            try:
                await api_client.call(
                    api_rpc, sim.servers["shard-fast"].addr, "work",
                    {"sleep": 0.01, "tag": "too-late"},
                    deadline_local=ctx.deadline, op="too-late",
                )
                steps.append({"step": "too-late", "ok": True})
            except DeadlineExceeded:
                steps.append({"step": "too-late", "ok": False, "refused_locally": True})

            ctx.mark(steps=steps)
            return {"steps": steps, "remaining": ctx.remaining()}

        sim.servers["api"] = RpcServer("api", sim.clocks["api"], api_handler)
        await sim.servers["api"].start()

        sim.front = RpcClient("front", sim.clocks["front"])
        return sim

    async def warm(self) -> None:
        """Measure every link before the request.  Probes are not calls."""
        assert self.front is not None
        for name in ("api", "search", "shard-fast", "proxy", "shard-slow"):
            await self.front.warm(self.servers[name].addr)
        search_rpc = self.clients["search"]
        for target in ("shard-fast", "proxy"):
            await search_rpc.warm(self.servers[target].addr)
        for rpc in (self.clients["api"], self.clients["proxy"]):
            for target in ("shard-fast", "search", "proxy", "shard-slow"):
                await rpc.warm(self.servers[target].addr)

    async def shutdown(self) -> None:
        for srv in self.servers.values():
            await srv.stop()


async def _work_handler(ctx: Context) -> object:
    sleep_s = float(ctx.params.get("sleep", 0.0) or 0.0)
    if ctx.deadline is not None and sleep_s + RESPONSE_RESERVE > ctx.remaining():
        # Not enough budget left to do the work: spend nothing.
        ctx.mark(refused=True)
        raise DeadlineExceeded(
            f"{ctx.service}: work {sleep_s:.3f}s does not fit {ctx.remaining():.4f}s"
        )
    if sleep_s > 0:
        await asyncio.sleep(sleep_s)
    return {"service": ctx.service, "slept": sleep_s,
            "tag": ctx.params.get("tag", ""), "at": ctx.clock.now()}
