# Pointwise request-budget delivery

A local RPC client + proxy that carries one request's time budget across
serial and parallel services, with seconds of clock skew between the machines
and an admission queue in front of the proxy.

```
python3 experiment.py          # end-to-end run, prints 27 checks
python3 -m unittest -v test_budget   # isolated unit tests
```

## The rule

The entry point turns the caller's **relative** limit into **one absolute
instant on its own clock**:

```
deadline_origin = front_clock.now() + limit
```

The instant travels unchanged on every hop. A receiver never re-starts the
clock from its arrival time; it maps the instant onto its own clock:

```
offset   = origin_clock - local_clock          # measured, cached per link
remaining = deadline - (local_clock.now() + offset)
```

Clock skew is removed by the measured offset, not by widening the deadline:
the only uncertainty left is the probe error `rtt/2` (≈0.03 ms locally).
Seconds of drift therefore neither reject a healthy request nor let an expired
one through. `budget.py:ClockProbe` is the NTP-style estimator: tightest RTT
wins, and a delayed probe is averaged in only if it agrees with the tight one.

Queueing is charged automatically because the deadline is absolute: the proxy
sleeps in its queue and, when it wakes, `deadline - now` has already shrunk by
the queue time. If the remaining budget is under `RESPONSE_RESERVE`, it answers
`queue_timeout` and **does not forward**.

## Wasted work

Nothing starts if the answer could not be delivered:

* `TracedClient.call` refuses locally (`refused += 1`, nothing recorded in
  `sent`) when `remaining <= cost + RESPONSE_RESERVE`. This is tested with the
  "too-late" step after the queue timeout.
* `ParallelGroup.first_success` returns the first success and **cancels** the
  siblings; an early return never leaves the slow branch running.
* A branch with `start_after` re-checks the budget at the moment it would
  actually start, so a branch whose work no longer fits is skipped (`SKIPPED`)
  and never sends.
* Cancelling the client call cancels the handler, which cancels its forwarded
  call; the proxy's connection closes and the backend's in-flight work is
  cancelled.

Before a call leaves the process the client checks against the **absolute
deadline**, never against a fresh timer, and every call put on the wire is
recorded in `SentCall` (`sent_at`, `deadline_local`, `ok`, `cancelled`,
`late`). The experiment's accounting compares the intended plan (start serial,
fan out fast+slow, queue one proxy call, then stop) with what actually went
out.

## One deliberate exception

A caller waits `CLIENT_GRACE` (150 ms) past its deadline for a reply that was
already on the wire. Without it, a refusal generated *at* the deadline (the
proxy's queue timeout) races the caller's own timeout and looks like a dropped
connection. The grace only lets the caller read a verdict; no new work can
start under it, and `TracedClient.late_responses()` still reports anything
that finished after the deadline.

## Files

| file | role |
| --- | --- |
| `budget.py` | clocks, skew probe, `TracedClient`, `ParallelGroup` |
| `rpc.py` | newline-JSON RPC, server, client, queueing proxy |
| `services.py` | the skewed two-machine simulation (front/api/search/shard/proxy) |
| `experiment.py` | scenarios A (budget) and B (cancel) + checks |
| `test_budget.py` | socket-free unit tests for the primitives |
