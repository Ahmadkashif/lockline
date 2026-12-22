# Customer brief: P16 Bare-metal Voice Agent (Lockline)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Fits the spec

**Customer:** Solo mobile locksmiths

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "Every call I miss with my hands in a door goes to a fake-local call-centre network."

**Evidence:** Line backed by a URL. Research vault entry `niches/locksmiths/solo-mobile-locksmiths/fix.md`.

## What changes in the build

- The offline agent answers as the locksmith's own line: it asks for the address, the lock type and what is locked (car, home or business).
- It quotes from a mock price table and says when the locksmith will call back.
- Barge-in and the latency waterfall stay as specced.

## The demo you show

A 2-minute lockout call with a barge-in ("I'm locked out, it's a car..."), then the latency waterfall.

## The number that answers the pain

Time from the caller's last word to the agent's first audio, p50 and p95 over 50 turns, plus quote accuracy on 20 scripted calls.

## Interview line

> A caller who is locked out hangs up and dials the next listing, so the waterfall is the product: every stage streams so the first word comes fast.

## Limits and guardrails

- The attorney-general cases are about fake-local networks, not answer speed. An answering agent doesn't stop the scams; it keeps the real locksmith's calls.
