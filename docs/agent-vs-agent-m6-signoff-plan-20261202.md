# M6 Next Plan — Correctness Before Sign-off

Date: 2026-12-02. Historical execution status: **complete**.
Post-acceptance review found new R10-R16 gaps; current sign-off requires changes.
See `docs/agent-vs-agent-m6-post-acceptance-review-20261202.md` and
`docs/agent-vs-agent-m6-remediation-plan-20261202.md` for the next gates.
Input: `docs/agent-vs-agent-m6-signoff-review-20261202.md` (R1-R9).
This document is the executed completion record for the five phases below;
the final evidence and artifact paths are in
`docs/agent-vs-agent-m6-acceptance.md`. Historical evidence is retained
unchanged.

## Execution rules

- Use local OpenRA, conda `openra`, local Qwen at `127.0.0.1:8000`; no Docker.
- Preserve unrelated JEPA/commander/single-agent and historical Connection.cs
  work. Do not reset, indiscriminately stage, commit or push the dirty trees.
- Add failing regressions before fixes. Record command, exit code, source/build
  identity and artifact paths. Mark source-confirmed, isolated and live evidence.
- Keep technical failures, valid competitive results, forensic records and
  complete state snapshots separate. Never use tick_limit as a win.
- Do not restart the daemon until its current sessions are accounted for.
  Rebuild/restart when required, then tie new runs to the actual launch manifest.
- Use ordinary serialized commits/steps for implementation; parallel policy
  decisions are appropriate, but no agent delegation is required by this plan.

## Phase 0 — Reconcile claims (completed by this review)

Publish the R1-R9 review; qualify historical acceptance/closure banners and
retain all old run paths. No production fix is claimed in this phase.

## Phase 1 — Make terminal artifacts and audit truthful (R2/R3/R4)

1. Add a protocol-level observation availability/error contract; synchronize
   both proto copies and generated bindings without renumbering existing fields.
2. Keep staged atomic publication. On serialization failure, publish explicit
   unavailable state, not an apparently valid empty game snapshot.
3. Centralize the two-runner final-state/result-matrix validator. Verify exact
   roster/winner membership and per-player outcomes for victory, elimination,
   draw, world_game_over, technical and truncation cases.
4. Log proposed, attempted and actually accepted requests separately; fallback
   no-op gets its actual request ID/commands/ack. Cross-check accepted nonempty
   submissions with final applied/cancelled/error receipts; a successful receipt
   RPC alone is not completeness. No-op receipt expectations must be explicit.
5. Represent forensic availability separately from complete game snapshots;
   never summarize unavailable economy/units as observed zeros.

**Exit gate:** regressions reject the empty-fallback and reversed-result probes,
both-win/both-lose/unknown winners, missing receipts and no-op log mismatches.
Valid technical exits retain empty winner/results and auditable diagnostics.
Run these tests against both runners, not just the real-time helper.

## Phase 2 — Unify lifecycle and synchronous operation ownership (R1/R4)

1. Introduce one closing/finalization owner and explicit active-work ownership
   shared by the real-time clock and synchronous RPC executor. Reject new work
   once closing starts; drain or quarantine before any World/recorder disposal.
2. Make concurrent Destroy idempotent and unable to enter legacy disposal for
   a closing match. Cover ready handoff, failed Start and cancellation rollback.
3. Remove unbounded observation serialization from the Abort control path.
   Bound control acknowledgement/drain waits; retain live resources if draining
   fails. “Abort requested” and “fully stopped” must be distinct outcomes.
4. Define synchronous cancellation before coding it: cancellation before a
   step starts has no effect; after execution starts, retain one owned execution
   and a durable/cacheable outcome for the same ID. Do not promise rollback of
   applied ticks. Exceptions record actual progress and a technical outcome;
   retries cannot execute an already-started step again.
5. Run both policies concurrently on immutable same-tick observations; enforce
   the remaining match budget across decisions/RPCs/cleanup, cancel and await
   tasks, and apply an explicit failed-policy policy (technical abort by default,
   any optional no-op mode separately labeled and audited).

**Exit gate:** deterministic barriers/fault hooks test each allocation/ready
handoff; concurrent advance/abort/double-destroy; stalled serializer; cancelled
queued/started step; partial-tick exception; lost response then identical retry;
and stalled/failed policies. Assert bounded response, no post-dispose access,
exactly-once disposal, no late registration, safe quarantine/recovery, complete
task cleanup and honest terminal availability. Do not use sleeps alone as the
proof that a cancellation hit the intended boundary.

## Phase 3 — Close observer and ingress boundaries (R5/R6)

1. Define observer-relative apparent owner/type/relationship for disguise and
   detection. Use it consistently for entity classification, spatial channels
   and target validation without exposing hidden true identity via errors.
2. Add real serializer/World fixtures for undetected/detected/re-hidden cloak,
   disguised spy, observer-specific identity and reveal; keep the current smoke.
3. Move immutable request shape/size validation before shared-match locking.
   Add per-player/session admission budgets for fresh, cached, malformed and
   Advance calls without breaking legitimate accelerated synchronous clients.
4. Define whether a player may submit multiple decisions at one tick; enforce
   the documented rule and preserve per-player queue fairness.
5. Put a byte budget on full-observation step retention; retain compact identity
   tombstones or a durable step journal so cache eviction cannot reexecute a
   committed step. Specify cache-full/exhaustion behavior and retry lifetime.

**Exit gate:** fairness transition assertions pass on all observation surfaces;
flood tests cover real-time and synchronous modes, fresh and cached IDs, while
the opponent retains measured service progress. Bound cache bytes/RSS and
verify identical retry/conflict semantics at retention/capacity boundaries.
Choose and record concrete latency/memory limits before running the stress test.

## Phase 4 — Prove replay equivalence and provenance (R7/R8)

1. Capture versioned exact-tick checkpoints from the owning simulation thread,
   not a polling watcher: sorted actor identity/owner/location/health, player
   economy/outcomes and deterministic engine/RNG state where appropriate.
2. Replay with the identical resolved map/rules/build manifest, emit the same
   checkpoints, and report the first mismatch. Include opening, command effects,
   intermediate combat and terminal checkpoints, not only the final tick.
3. Separate `replay_structural`, `replay_playback` and `replay_state_equivalent`
   with validation version, expected checkpoints, evidence path and errors.
   Missing evidence is unvalidated, never implicitly true.
4. Produce immutable launch/build provenance tied to loaded module identity and
   verified binary hashes, relevant dirty/untracked source content, and resolved
   map/rules/dependencies. Avoid a lazy hash of a mutable DLL being called a
   loaded-byte hash. Detect launch-manifest drift rather than silently trusting it.

**Exit gate:** natural-win, sync and technical-exit replays match every required
checkpoint. An altered order at unchanged duration fails; missing checkpoints
fail. Replaced binaries and changed map/rules/source content are detectable.
Attach new validation sidecars to historical runs; do not rewrite old evidence.

## Phase 5 — Run a controlled acceptance matrix (R9, after Phases 1-4)

Publish checked-in reusable configurations and a scenario ledger. Proposed
minimum for the next sign-off (record any agreed change before execution):

| Group | Required cases | Pass condition |
|---|---|---|
| Referee | Same map/rules/role configs, seeds 101/202/303; swap attacker role across players for each seed | Natural terminal outcome matches surviving side; no forced WinState; explicit asymmetric script fixture |
| Draw | Engine-native simultaneous destruction fixture | Same terminal tick, no winner, both draw; no result injection |
| Limits | Tick, wall and decision limits; surrender; engine/policy failure | Correct competitive/technical semantics and availability flags |
| Sync | Shared-tick decisions, budget bounds, retry/conflict/cancellation/partial failure | Exactly-once ordered execution, no accidental extra ticks, bounded shutdown |
| Lifecycle | Deterministic allocation/handoff faults, double destroy, active advance, recovery | One resource owner/finalizer, no leaked active work, safe quarantine |
| Ingress | Fresh/cached/invalid flood versus an active opponent in both modes | Predeclared latency/progress and memory budgets met |
| Fairness | Cloak/detection/disguise/reveal and hidden targeting | Observer-relative fields/tensors/errors agree |
| Local model | Pure Qwen vs script in both slots, seeds 101/202/303; pure/pure and demo audit-positive fixture; model timeout/failure | Honest results, task cleanup, zero pure strategy injection; no requirement to invent a model win |
| Replay/build | Each terminal category, negative tamper/drift cases | Manifest match and checkpoint equivalence; negative cases fail closed |

For each run retain full resolved config/hash, seed, map/rules/build/source
identity, policy/profile, raw/repaired/sanitized/injected audit, receipts,
terminal availability/results, replay/checkpoints and command/exit logs.

Finish with full Python tests, a fresh local engine build and `TZ=UTC` engine
tests, proto equality, both repository diff checks and an M6-only diff review.
Do not silently inherit historical test counts as the new result.

**Final gate:** every R1-R9 item has a linked regression and the applicable live
evidence; ledger entries are pass/fail/not-run with reasons; no unconditional
sign-off while a required case remains open. Model competence is reported
separately from infrastructure acceptance. Event interrupts/free-for-all/rendered
presentation stay out of scope; the correctness gaps above do not.

## Implementation result

The earlier “immediate next slice” was completed in this order: shared
policy-dict/result-matrix regressions, unavailable snapshots, receipt
reconciliation, fallback audit identity, active-operation/closing ownership,
concurrent sync decisions and budgets, disguise-relative observations,
byte-bounded step retention, state checkpoints, provenance manifests, then the
controlled scenario matrix. No planned implementation item remains open within
the stated two-player scope.


## Completion outcome

All five phase gates were executed against the final clean build:

- Phase 1: unavailable-snapshot/result-matrix/receipt/fallback regressions and
  live technical exits pass.
- Phase 2: lifecycle cancellation/recovery, init fault injection at five
  stages, concurrent destroy, active advance/destroy, concurrent decisions,
  policy timeout/failure and identical-ID Advance retry are covered.
- Phase 3: cloak + disguise transitions, tensor/entity/target agreement,
  pre-lock shape rejection, one decision/tick, cached-retry budget, bounded step
  cache/tombstones, and flood service progress pass.
- Phase 4: 18 final replays are structurally valid, reach the expected tick and
  match canonical state checkpoints; altered-order and tampered/missing
  checkpoint cases fail closed; build/source/rules/map identity is recorded.
- Phase 5: six same-map side-swaps (seeds 101/202/303), simultaneous draw,
  wall/decision/technical exits, sync matrix and pure/demo/failure model runs
  are recorded with paths in the acceptance report.

See `docs/agent-vs-agent-m6-acceptance.md` for test counts, hashes, limitations
and the complete run ledger.
