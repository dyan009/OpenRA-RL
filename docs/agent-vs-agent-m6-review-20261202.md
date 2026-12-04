# Agent-vs-Agent M6 Review and Next Plan

> Follow-up (2026-12-02): all blanket closure statements below are historical
> and superseded. Fixes and executed evidence exist, but sign-off remains
> **Request changes**; see `docs/agent-vs-agent-m6-signoff-review-20261202.md`
> for the latest R1-R9 (a new review-local numbering) and
> `docs/agent-vs-agent-m6-signoff-plan-20261202.md` for the active next plan.
> Historical review details follow, not a current acceptance declaration.

Review date: 2026-12-02. Scope: the current uncommitted M6 implementation in the
root repository and local OpenRA submodule.

> **Resolution status (2026-12-02):** R1-R8 have implementation and test
> coverage; see `docs/agent-vs-agent-m6-acceptance.md` for executed evidence.
> Residual gaps are stated there: no observed natural elimination in the long
> script match, no synchronous `AdvanceMatch` baseline, and structural rather
> than rendered replay playback.

## Verdict at review time

The real-time shared-World happy path was demonstrated, but at review time this
was an M6 prototype, not yet a fully accepted fair, reproducible dual-agent
environment.
The historical tick-limit match is evidence of asynchronous progress and combat;
it is not evidence of a naturally completed game or pure-LLM control. The
synchronous `AdvanceMatch` baseline is not implemented: `real_time=false` falls
back to the legacy session path, not a synchronous two-agent match.

Evidence labels below distinguish source-confirmed defects, reproduced defects,
and risks still requiring fault-injection or engine integration tests.

## Findings

### R1 — P1: Fair observations still expose information outside player knowledge

- `OpenRA/OpenRA.Mods.Common/Traits/Player/ObservationSerializer.cs:217` and
  `:504` use shroud visibility for enemy records and spatial density, without
  actor visibility modifiers. `OpenRA/OpenRA.Game/Actor.cs:520-527` also checks
  `IVisibilityModifier`; `OpenRA/OpenRA.Mods.Common/Traits/Cloak.cs:294-301`
  explicitly hides undetected cloaked actors. Therefore visible terrain is not
  sufficient to expose an actor. This is source-confirmed; no cloaking scenario
  was executed in this review. Disguise semantics need a separate audit.
- `ObservationSerializer.cs:531-534` reads live resource density for any explored
  cell, including cells currently outside vision. It does not maintain the
  player's last-seen resource state.
- `RLMatchCoordinator.cs:54-65,431` publishes every player's actual home cell;
  `openra_env/multi_agent/runner.py:316-318` injects the opponent's cell into the
  policy observation even when fair mode is enabled. Public spawn candidates
  and the actual opponent assignment should be separate policy choices.
- Fix: define explicit observation profiles; apply native player visibility to
  both entity lists and tensors, use last-seen state or mask dynamic fogged
  resources, and make actual opponent-spawn disclosure an explicit option.

### R2 — P1: Invalid player selection and incomplete initialization cleanup

- `RLMatchCoordinator.cs:139-145` filters requested IDs without verifying exact
  membership or requiring two distinct selected players. The pre-filter bridge
  count check in `RLSessionManager.cs:490` does not protect this invariant.
- Live reproduction: create two rl-agent slots with `player_ids=['Multi0']`;
  creation succeeds and returns only `['Multi0']`. The unselected bridge remains
  on legacy behavior while the selected player's clock ticks the same World.
- `openra_env/multi_agent/config.py:73-93` accepts two identical player IDs.
  Reproduction returned `['Multi0', 'Multi0']` without error.
- `runner.py:71-83` creates the server session and assigns players before entering
  its cleanup `try/finally` at line 115. A fake-client test returning no players
  raises `Engine created fewer players than configured` with both
  `destroyed=False` and `channel_closed=False`.
- `RLBridgeService.cs:203` does not pass request cancellation into readiness;
  `RLSessionManager.cs:198-202,218-233` lacks a complete initialization outcome
  and rollback contract. A failed/cancelled create may leave state behind.
- Fix: validate the complete roster before registering a match, wrap all client
  acquisition in cleanup, and use cancellable readiness with transactional
  initialization/rollback. Readiness must mean initial snapshots exist, not just
  that `Matches` contains a player list.

### R3 — P1: Idempotency silently expires after 64 subsequent requests

- `RLMatchCoordinator.cs:451-467,562-575` forgets both responses and fingerprints.
  A late retry is revalidated or requeued as a fresh command, violating an
  unqualified promise that request IDs prevent repeated execution.
- Live reproduction: deploy with ID `review-first`, send 65 empty batches, then
  retry the original payload. Original: `(True, 'queued', tick=1)`; retry:
  `(False, 'invalid_command', tick=15)` after the MCV had transformed. This proves
  it is no longer the cached request; replayable actions could be queued again.
- Fix: a bounded sequence-number/retry-window contract that rejects expired
  IDs, or lifetime deduplication with explicit resource limits. Never treat a
  forgotten retry as a new action. Use unambiguous canonical payload identity.

### R4 — P1: Terminal outcomes and persisted terminal observations are unreliable

- `runner.py:164-198` cancels player loops and writes `_last_summary`, which is
  updated only after a decision submission (`:350-353`). The terminal branch
  (`:301-312`) never saves a final observation. In the historical 4500-tick
  artifact, player summary ticks are 4300 and 4485, not 4500. Military counts
  cited previously are last-observed counts, not verified final counts.
- `RLMatchCoordinator.cs:323-364,579-589` classifies error/abort as non-truncated
  and returns `draw` if no winner exists. If a player had already been marked
  Won during an engine error, it may even report a win for the technical exit.
  A technical failure must not become a competitive result.
- `PublishLocked` (`:335-352`) swallows per-player serialization failures, so
  one player can retain a stale non-terminal payload while wrapper fields claim
  the match has ended. This failure mode needs fault injection.
- `runner.py:297-301` ignores same-tick terminal updates before checking `done`.
- Fix: explicit competitive versus technical terminal categories; stable,
  same-tick final snapshots; runner fetches both final observations before
  destroying the World. Handle same-tick terminal revisions explicitly.

### R5 — P1 for evaluation: Default behavior is a guided hybrid, not pure LLM

- `config.py:24` defaults `attack_nudge=True`. `llm.py:317-349` appends attacks;
  `:387-417,454-469` supplies a scripted recommended build/combat progression.
- `llm.py:155-188` also blocks strategic choices, including a second war factory
  and deploying another MCV once a construction yard exists. These are not
  solely legality/duplicate checks. A direct reproduction of a requested second
  `weap` build with sufficient cash and availability returns `[]`.
- Fix: explicit `pure`, `guided`, and `demo` policy profiles; default evaluation
  to pure with transparent static prompting. Log raw model output, validation
  removals, recommended-action assistance, and injected actions separately. A
  guided match is still useful but cannot establish pure-model capability.

### R6 — P2: Attack-target fallback uses the wrong coordinate schema

- `_compact_state` converts `cell_x/cell_y` to `x/y` (`llm.py:419-441`), then
  passes those compact objects to `_attack_target` (`:457`), which reads
  `cell_x/cell_y` (`:374-375`) and silently uses zeros.
- Offline reproduction: own unit at (10,20), map 112x54, no visible opponent or
  disclosed spawn. Expected current fallback heuristic: (102,34); actual:
  (110,52). Opponent-spawn injection masks the bug during the default demo.
- Fix: one typed coordinate schema; do not expose privileged state to work
  around a coordinate bug. Whether reflected coordinates are a useful scouting
  heuristic is a separate strategy choice.

### R7 — P2: Unbounded request work can interfere with the match clock

- `RLMatchCoordinator.cs:435-551` validates an unrestricted command list while
  holding the same lock used for ticking. `Pending` has no application-level
  cap; `ApplyPendingActionsLocked` (`:269-280`) drains all of one player's work
  before the other player's work. Large or frequent valid requests can delay
  simulation and the opponent. This risk was not load-tested against the shared
  daemon in this review.
- Execution-time rejection results are only logged. The client receives queue
  validation results, not later command issuance/rejection or confirmed engine
  effects. These stages must not be conflated.
- Fix: request size/rate/queue limits, fair per-tick drain budgets, and receipts
  keyed by request ID plus original command index. Define separately queued,
  issued, rejected, and, where observable, effective outcomes.

### R8 — P2: Compatibility and legacy routing need explicit coverage

- Generated Python stubs now enforce protobuf 7.35.1 and grpcio 1.85.4 while
  `pyproject.toml:11-13` still allows protobuf 4.25 and grpcio 1.60. The lower-bound
  mismatch already existed, but regeneration raises the actual requirements.
- Python and engine protos differ on `PATROL=22`. This divergence is pre-existing
  (the root HEAD already contains PATROL), not proven to be introduced by M6.
  Do not silently remove the existing client's action when aligning schemas.
- `RLBridgeService.cs:69-127` still allows legacy streaming to select an arbitrary
  primary bridge; it does not reject managed matches. Because managed bridge
  ticks return early, streaming can attach yet not produce normal observations.
  `GetState` also bypasses the match snapshot/terminal-state authority.
- `MatchState.Stop` ignores the boolean result of thread Join at
  `RLMatchCoordinator.cs:609`, after which destruction disposes the World
  (`RLSessionManager.cs:257`). Require explicit worker termination before
  disposal. This shutdown risk needs a targeted stalled-worker test.
- Fix: reproducible generation/dependencies, explicit legacy-match rejection or
  routing, and fault-tested ordered shutdown. Also return and persist the actual
  random seed: `seed=0` randomizes the lobby (`RLSessionManager.cs:574`), but the
  create response currently echoes zero (`RLBridgeService.cs:211`).

## Verification performed in this review

No model inference was run and no existing process was restarted or killed.
The two live probe sessions used the existing local daemon and were each
destroyed in `finally`; these validate the running daemon, not an assertion that
its loaded assembly is byte-identical to every current source file.

1. `python -m pytest -q tests/test_multi_agent_m6.py tests/test_llm_agent.py tests/test_memory.py`
   using `/home/aaron/miniconda3/envs/openra/bin/python`: **51 passed**.
2. Selected bridge/environment/config/CLI/planning/reward/models/MCP/arena tests:
   **593 passed, 12 failed**. All 12 failures observed are imports of
   `mcp.server.fastmcp` under installed MCP 2.x. No dependency was changed by this
   review; these failures are not attributed to M6 without a controlled baseline.
3. Direct offline/live probes reproduced R2, R3, R6 and the strategic build cap.
4. Read the historical `20261201-174456-deb6e0/match.json` to confirm R4's stale
   summaries. Historical dates in directory names are not replaced or relabeled.
5. Existing five M6 unit tests cover helpers, not engine lifecycle, fairness,
   idempotency expiry, or final snapshot consistency. The smoke script prints
   `IDEMPOTENCY_FAILED` without failing its process at line 113 and does not
   assert time progress or successful deployment; its exit code is insufficient.

This is not a full-suite pass, a fresh engine build, replay playback validation,
or a new natural-victory demonstration.

## Next implementation plan

Do not tune prompts or merely lengthen the LLM match before fixing the acceptance
contract. Keep production fixes separate from unrelated existing JEPA work.

| Phase | Deliverable | Acceptance gate |
|---|---|---|
| 1. Contracts and lifecycle | Regression tests for R2/R3/R4; distinct validated two-player roster; cancellable ready/create; cleanup on every exit; technical versus competitive outcomes; confirm shutdown | Invalid/missing/duplicate IDs fail before a running match is registered; injected initialization/cancellation/shutdown failures leave no World/clock/registry leak; late retries never execute as new; error/abort never count as wins/draws |
| 2. Fairness and policy profiles | Native visibility in entities and tensor; fogged-resource policy; explicit actual-spawn disclosure; pure/guided/demo profiles; unified coordinates | Undetected cloaked actor appears in neither entities nor tensor and cannot be actor-targeted; fogged resources cannot reveal unseen updates; pure mode exposes no undiscovered assigned spawn and adds/removes no strategic commands; coordinate regression passes |
| 3. Clock and action accountability | Request and queue bounds; bounded fair draining; original-index execution receipts; locked published snapshots; legacy routing isolation | Slow/no agent inference does not stop ticks; submission flood is bounded without starving opponent; queued versus issued/rejected is traceable; legacy RPC cannot attach to or advance managed matches |
| 4. Artifacts and compatibility | Fetch/persist both terminal observations; match-scoped replay identity; resolved seed/config/git dirty-state provenance; aligned generated-code dependencies and schema; repair environment regressions | Both final payloads and summaries equal terminal tick and done state; no fallback to another session's replay; replay actually loads/plays; clean documented environment imports all supported workflows; selected and full regression results recorded |
| 5. End-to-end acceptance | Re-run on fixed source/build with local OpenRA + conda openra + Qwen on :8000; retain versioned evidence | Assert no-action ticking, concurrent decisions, ownership, dedup after window, natural elimination, surrender, mutual destruction/draw, tick/wall limits, faults and cleanup; exercise swapped sides/seeds; separate pure and demo results |

Acceptance evidence must include commands, exit codes, build identity, resolved
config, terminal snapshots, receipts and replay path. A naturally completed
scripted scenario validates the engine referee; pure Qwen matches must report
their actual outcomes without promising a model win or relabeling truncation.

### Scope decision after stabilization

If the original M0-M5 synchronous baseline remains a mandatory deliverable, add a
separate follow-up implementing `AdvanceMatch`: collect both players' commands,
advance one shared tick budget, then publish same-tick observations. Synchronous
and real-time modes must be mutually exclusive in the coordinator and tested.
Do not treat the legacy single-agent path as that baseline. If the scope is
real-time-only, explicitly revise the milestone contract instead of claiming the
entire original M0-M6 plan is complete.

### Suggested commit boundaries

1. Test and lifecycle/idempotency/terminal fixes.
2. Fairness and pure/guided/demo separation.
3. Bounded clock actions and receipts.
4. Artifacts, protocol/dependencies, regression and acceptance documentation.

Commit only intentionally reviewed changes in each repository; retain the
pre-existing uncommitted work. Do not update the root submodule pointer before
the intended engine changes have a reviewable commit.
