# M6 Stabilization Plan — Historical Delivery Record

Date: 2026-12-02. Status: **complete; superseded by the final acceptance**.

> The earlier review found R1-R9; the executed closure is recorded in
> `docs/agent-vs-agent-m6-signoff-plan-20261202.md` and the final evidence in
> `docs/agent-vs-agent-m6-acceptance.md`. “Gate met” entries below record the
> earlier narrow evidence and are retained for history.

This document replaces the earlier proposal with the delivered artifacts and
gates. Original fixes improved F1-F9, but unconditional closure is withdrawn;
the sign-off review maps residual issues to each original finding.

## Delivered by phase

### Phase 1 — Correctness and trustworthy finalization

- Native visibility is used consistently for entity lists, spatial density and
  actor targeting. The live cloak smoke verifies an undetected actor does not
  leak through either observation surface.
- Both players' observations are staged before publication; a final
  serialization failure replaces both with explicit empty terminal snapshots.
- The runner requires a confirmed terminal state, validates wrapper/inner
  tick/done/result consistency, reports snapshot/receipt errors, and never
  certifies a nonterminal or inconsistent match.
- `max_history_turns=0` now clears history instead of retaining all turns.
- Policy audit records raw, repaired, sanitized and injected command identities.

**Historical gate at that phase:** 721 Python tests; nonterminal/inconsistent/receipt-failure
regressions; live cloak smoke.

### Phase 2 — Transactional lifecycle and bounded shutdown

- Session initialization owns local resources until an atomic ready handoff and
  rolls them back on failure/cancellation.
- A match is registered only after `Start()` succeeds; cancellation cannot
  race a registered-but-unstarted clock.
- `Stop()` signals without taking the tick lock, bounds total shutdown, and
  quarantines non-stopping matches for retry instead of disposing live state.
- Lifecycle smoke cancels five creates and then completes a clean recovery
  match.

**Gate met:** lifecycle smoke; bounded-stop regression; no observed leak or
late-start after cancellation.

### Phase 3 — Bounded ingress and exact identity

- Request shape is checked before hashing, but still inside the shared lock (R6).
- Request identity uses a length-delimited SHA-256 digest, including
  `expected_tick`; delimiter-like payloads cannot collide.
- Cached retries retain lifetime idempotency while consuming ingress budget.
- The synchronous barrier gates advancing, not ingress; it currently bypasses
  the real-time token bucket and needs explicit admission limits (R6).

**Gate met:** request-shape tests, fingerprint-collision regression, live M6
smoke with lifetime retry/conflict/receipts/rate limit.

### Phase 4 — Replay fidelity and build identity

- EchoConnection records the effective receive frame and the bootstrap frame,
  matching live OrderManager delivery.
- Native headless playback exits at `FinalGameTick`; all acceptance replays
  reach their exact tick.
- `match.json` records engine version, an assembly-path disk SHA-256, capped git
  status lists and engine binary disk hashes; loaded/source/map identity is
  not fully attested (R8).

**Gate met:** frame regression; replay playback for elimination (8225),
independent Multi1 victory (6799), sync (500), wall timeout (26), pure, pure-vs-pure and
demo (600).

### Phase 5 — Scenario acceptance

- Natural elimination at tick 8225 with no surrender/forced WinState.
- Independent Multi1 natural victory at tick 6799 on a different fixture;
  not a matched side-swap experiment (R9).
- Synchronous 500-tick baseline with complete artifacts.
- Pure Qwen vs script, pure Qwen vs Qwen, and demo runs with honest outcomes.
- Wall/decision/tick limits, surrender, technical abort and lifecycle faults.

**Gate met:** see `docs/agent-vs-agent-m6-acceptance.md`.

## Scope decisions

- The synchronous `AdvanceMatch` baseline is implemented, not left as a
  fallback to the legacy single-agent API. Real-time and synchronous modes are
  mutually exclusive (`AdvanceMatch` on a real-time match returns
  `real_time_match`).
- M6 remains exactly two external players.
- Event interrupts and rendered replay presentation remain out of scope; they
  are not claimed as completed.
- Natural-elimination scenarios use explicitly labeled script asymmetries and
  public spawns. They validate the engine referee and terminal pipeline, not
  pure-LLM capability.

## Commit guidance

Preserve unrelated dirty files (JEPA, single-agent, commander, historical
`Connection.cs` work). Stage only reviewed M6 changes, commit reviewed engine
changes before updating the root submodule pointer, and keep historical
artifacts unchanged.
