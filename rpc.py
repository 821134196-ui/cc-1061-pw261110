"""Minimal local RPC: newline-delimited JSON over TCP.

Only what the budget experiment needs: absolute deadlines on the wire,
NTP-style clock probes, and cancellation propagation (closing a connection
cancels the handler and everything it forwarded).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from budget import (
    Clock,
    ClockProbe,
    DeadlineExceeded,
    QueueTimeout,
    RemoteError,
    RESPONSE_RESERVE,
    ServiceError,
    TracedClient,
)

# A caller waits past its deadline for a reply that was already on the wire
# when the deadline passed.  A refusal generated *at* the deadline (a proxy
# admission timeout, a callee declining work) travels in microseconds, so a
# small grace is enough to read it instead of seeing a dropped connection.
# The grace never allows new work to start: every dispatch is still checked
# against the absolute deadline.
CLIENT_GRACE = 0.15


@dataclass
class ReceivedCall:
    service: str
    method: str
    at: float
    deadline: Optional[float]
    remaining: Optional[float]
    ok: bool = False
    cancelled: bool = False
    error_code: Optional[str] = None
    done: Optional[float] = None
    extra: dict = field(default_factory=dict)

    def duration(self) -> float:
        return (self.done if self.done is not None else self.at) - self.at


class Context:
    def __init__(self, server: "RpcServer", method: str, params: dict,
                 deadline: Optional[float], rec: ReceivedCall) -> None:
        self.server = server
        self.method = method
        self.params = params
        self.deadline = deadline
        self.rec = rec

    @property
    def clock(self) -> Clock:
        return self.server.clock

    @property
    def service(self) -> str:
        return self.server.name

    def remaining(self) -> float:
        if self.deadline is None:
            return float("inf")
        return self.deadline - self.clock.now()

    def mark(self, **kw) -> None:
        self.rec.extra.update(kw)


Handler = Callable[[Context], Awaitable[object]]


class RpcServer:
    def __init__(self, name: str, clock: Clock, handler: Handler) -> None:
        self.name = name
        self.clock = clock
        self.handler = handler
        self.received: list[ReceivedCall] = []
        self.addr: tuple[str, int] = ("", 0)
        self._srv: Optional[asyncio.AbstractServer] = None

    async def start(self) -> "RpcServer":
        self._srv = await asyncio.start_server(self._on_conn, "127.0.0.1", 0)
        host, port = self._srv.sockets[0].getsockname()[:2]
        self.addr = (host, port)
        return self

    async def stop(self) -> None:
        if self._srv is not None:
            self._srv.close()
            await self._srv.wait_closed()

    async def _on_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        tasks: set[asyncio.Task] = set()
        write_lock = asyncio.Lock()
        try:
            while True:
                try:
                    line = await reader.readline()
                except (ConnectionError, asyncio.CancelledError):
                    break
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    break
                if msg.get("m") == "__clock__":
                    ts = self.clock.now()
                    async with write_lock:
                        writer.write((json.dumps({"ts": ts}) + "\n").encode())
                        await writer.drain()
                    continue
                task = asyncio.create_task(self._serve(msg, writer, write_lock))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        finally:
            for task in list(tasks):
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _serve(self, msg: dict, writer: asyncio.StreamWriter,
                     write_lock: asyncio.Lock) -> None:
        method = msg.get("m", "")
        params = msg.get("p") or {}
        deadline = msg.get("d")
        now = self.clock.now()
        rec = ReceivedCall(
            service=self.name, method=method, at=now, deadline=deadline,
            remaining=None if deadline is None else deadline - now,
        )
        self.received.append(rec)
        ctx = Context(self, method, params, deadline, rec)
        reply: dict
        try:
            value = await self.handler(ctx)
            rec.ok = True
            reply = {"ok": True, "v": value}
        except asyncio.CancelledError:
            rec.cancelled = True
            rec.error_code = "cancelled"
            raise
        except QueueTimeout as exc:
            rec.error_code = "queue_timeout"
            reply = {"ok": False, "e": {"code": "queue_timeout", "msg": str(exc)}}
        except DeadlineExceeded as exc:
            rec.error_code = "deadline"
            reply = {"ok": False, "e": {"code": "deadline", "msg": str(exc)}}
        except ServiceError as exc:
            rec.error_code = exc.code
            reply = {"ok": False, "e": {"code": exc.code, "msg": exc.message}}
        except RemoteError as exc:
            rec.error_code = exc.code
            reply = {"ok": False, "e": {"code": exc.code, "msg": exc.message}}
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller
            rec.error_code = "internal"
            reply = {"ok": False, "e": {"code": "internal", "msg": repr(exc)}}
        finally:
            rec.done = self.clock.now()
        try:
            async with write_lock:
                writer.write((json.dumps(reply) + "\n").encode())
                await writer.drain()
        except Exception:
            rec.error_code = rec.error_code or "reply_lost"


class RpcClient:
    """One process-local client with a cached offset per peer.

    Offsets survive across connections, so a probe is paid once per peer per
    ``CLOCK_REFRESH_S``.  Probes are counted separately from business calls.
    """

    def __init__(self, name: str, clock: Clock, probe: Optional[ClockProbe] = None) -> None:
        self.name = name
        self.clock = clock
        self.probe = probe or ClockProbe()
        self.probe_calls = 0

    def _key(self, addr: tuple[str, int]) -> str:
        return f"{addr[0]}:{addr[1]}"

    async def probe_peer(self, addr: tuple[str, int]) -> float:
        self.probe_calls += 1
        reader, writer = await asyncio.open_connection(*addr)
        try:
            t1 = self.clock.now()
            writer.write((json.dumps({"m": "__clock__"}) + "\n").encode())
            await writer.drain()
            line = await reader.readline()
            t4 = self.clock.now()
            if not line:
                raise ConnectionError("clock probe closed")
            remote = json.loads(line)["ts"]
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        return self.probe.finish(self._key(addr), t1, t4, remote).offset

    async def warm(self, addr: tuple[str, int]) -> None:
        await self.probe_peer(addr)

    async def offset(self, addr: tuple[str, int]) -> float:
        key = self._key(addr)
        cached = self.probe.fresh(key, self.clock.now())
        if cached is not None:
            return cached.offset
        return await self.probe_peer(addr)

    async def request(
        self,
        addr: tuple[str, int],
        method: str,
        params: dict,
        *,
        deadline_local: Optional[float] = None,
    ) -> object:
        off = await self.offset(addr) if deadline_local is not None else 0.0
        reader, writer = await asyncio.open_connection(*addr)
        try:
            wire: dict = {"m": method, "p": params}
            if deadline_local is not None:
                # Express the instant on the receiver's clock.  The receiver
                # then subtracts its own clock; no re-start of the budget.
                wire["d"] = deadline_local + off
            writer.write((json.dumps(wire) + "\n").encode())
            await writer.drain()
            wait = None
            if deadline_local is not None:
                wait = max(CLIENT_GRACE, deadline_local + CLIENT_GRACE - self.clock.now())
            try:
                line = await asyncio.wait_for(reader.readline(), timeout=wait)
            except asyncio.TimeoutError:
                raise DeadlineExceeded(
                    f"{self.name}: no reply from {addr} before the deadline"
                ) from None
            if not line:
                raise ConnectionError(f"{self.name}: peer closed {addr}")
            reply = json.loads(line)
            if not reply.get("ok"):
                err = reply.get("e") or {}
                raise RemoteError(err.get("code", "unknown"), err.get("msg", ""))
            return reply.get("v")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


# --------------------------------------------------------------------------
# Proxy
# --------------------------------------------------------------------------


def make_proxy(name: str, clock: Clock, rpc: RpcClient, backend: tuple[str, int]):
    """Forwarding proxy with a deterministic admission delay.

    It is a normal RPC service, so a caller's deadline is already expressed on
    the proxy's clock.  It sleeps for ``queue_s`` (admission queue) and only
    then decides whether to forward.  The wire deadline never changes, so the
    queue time is automatically charged to the budget.
    """

    forwarder = TracedClient(f"{name}-forwarder", clock)

    async def handler(ctx: Context) -> object:
        queue_s = float(ctx.params.get("queue_s", 0.0) or 0.0)
        ctx.mark(queue_s=queue_s, served_at=ctx.clock.now())
        if queue_s > 0:
            if ctx.deadline is None:
                await asyncio.sleep(queue_s)
            else:
                # Admission waits no longer than the budget allows.  Leaving
                # the queue *at* the deadline (rather than after the full
                # queue time) is what makes this a queue timeout.
                limit = ctx.deadline - ctx.clock.now() - RESPONSE_RESERVE
                if queue_s >= limit:
                    await asyncio.sleep(max(0.0, limit))
                    ctx.mark(forwarded=False, after_queue=ctx.remaining())
                    raise QueueTimeout(
                        f"{name}: admission queue exceeded the budget "
                        f"({ctx.remaining():.4f}s left)"
                    )
                await asyncio.sleep(queue_s)
        after_queue = ctx.remaining()
        forwarded = False
        if ctx.deadline is not None:
            if after_queue <= RESPONSE_RESERVE:
                ctx.mark(forwarded=False, after_queue=after_queue)
                raise QueueTimeout(
                    f"{name}: admission queue {queue_s:.3f}s left {after_queue:.4f}s of budget"
                )
            forwarded = True
            ctx.mark(forwarded=True, after_queue=after_queue)
        op = f"forward:{ctx.params.get('tag', ctx.method)}"
        try:
            return await forwarder.call(
                rpc, backend, "work", {"sleep": ctx.params.get("sleep", 0.0),
                                       "tag": ctx.params.get("tag", "")},
                deadline_local=ctx.deadline, op=op,
            )
        finally:
            ctx.mark(forwarded_calls=len(forwarder.sent))

    return handler, forwarder
