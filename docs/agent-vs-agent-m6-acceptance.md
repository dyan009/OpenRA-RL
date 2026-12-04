# Agent-vs-Agent M6 — Final Stabilization Acceptance

Date: 2026-12-02. Scope: local OpenRA build from this repository, no Docker,
conda env `openra`, vLLM `qwen3.6-35b-a3b` on `http://127.0.0.1:8000/v1`.

> **Post-review remediation accepted (2026-12-02).** R10-R16 were implemented
> and re-verified against a clean build. The current two-player stability gates
> pass; the historical evidence below is retained, and residual scenario limits
> are listed in section 10.7. See
> `docs/agent-vs-agent-m6-post-acceptance-review-20261202.md` and
> `docs/agent-vs-agent-m6-remediation-plan-20261202.md`.

Historical acceptance status: **all five stabilization phases implemented and accepted for the
two-player scope below.** This report supersedes the earlier “Request changes”
acceptance state while retaining every historical run path. The prior review
findings and the exact closure evidence are mapped in
`docs/agent-vs-agent-m6-signoff-review-20261202.md`. A later review found new
R10-R16 gaps; section 10 records their remediation and the new final ledger.

## 1. Final gates

| Phase | Status | Evidence |
|---|---|---|
| 1. Correctness and truthful finalization | Pass | shared state/result-matrix validator; explicit unavailable snapshots; receipt reconciliation; both-runner regressions |
| 2. Lifecycle and synchronous ownership | Pass | active-operation drain, one closing owner, bounded abort, concurrent destroy, init fault injection, concurrent decisions |
| 3. Observer and ingress boundaries | Pass | disguise-safe entities/tensor/targeting; pre-lock shape checks; one decision/tick; byte-bounded step cache/tombstones; flood smoke |
| 4. Replay equivalence and provenance | Pass | exact-tick state checkpoints, native replay comparison, negative tamper test, launch/hash/MVID/source/rules/map manifests |
| 5. Controlled scenario matrix | Pass | six controlled side-swaps, simultaneous draw, limits, sync, lifecycle, ingress, fairness, model and replay matrices |

At the historical acceptance, no correctness blocker was recorded for the
implemented two-player paths. The subsequent review linked above identifies
new blocking gaps; the table is a historical gate record, not current closure.
Original scope limitations are stated in section 9.

## 2. Build and test gates

Clean build (all generated protocol code rebuilt):

```text
cd OpenRA
PATH=$HOME/.dotnet:$PATH make clean
PATH=$HOME/.dotnet:$PATH make
0 warnings, 0 errors
OpenRA.Mods.Common.dll SHA-256
A1A618A4055E1C87AAF6FF180EB4FFF124D6A63184EBF806D5537A878B023F16
```

Regression results:

```text
Python: /home/aaron/miniconda3/envs/openra/bin/python -m pytest -q
734 passed, 2 skipped in 9.42s

Engine: TZ=UTC PATH=$HOME/.dotnet:$PATH \
  dotnet test OpenRA.Test/OpenRA.Test.csproj --no-build
495 passed, 2 skipped, 0 failed (497 total)

proto diff: PROTO_SYNCED
git diff --check + git -C OpenRA diff --check: DIFF_CHECK_OK
scripts and multi_agent compileall: COMPILE_OK
```

The final live runs recorded source manifest
`fcf5020bb5b8aa8fbd008be43637c4410ed14d8fbbebcc478f616f8ec53d386c`,
engine-source manifest
`2bd9d12c9295bf9c3653e5b873c34dbbe24772690a18baf41df4371c205f0b99`,
and rules manifest
`ab0cf946e188cf3951098be6ad639535e558e6819fa7fdb912257ecf1880666f`.
The Singles map hash is
`6E9D5FF16175854382559EB819CFCD6160252936BB88D2EA84FF161EEBC8A7E1`;
the elimination map hash is
`2EFE5069882A877070656FB1BC3C47E4A4E70BF5476E94D1AB797B46CBCCD147`.

Provenance improvement: `CreateSessionResponse` reports engine MVID, launch
assembly-path hash, current path hash, stability flag, and resolved map
source/hash. `match.json` records these plus source, engine-source, rules and
engine-binary manifests. A deliberate on-disk binary append produced:

```text
launch=A1A618A4055E current=91ECBF285010 stable=False
restored=A1A618A4055E current=A1A618A4055E stable=True
```

This is launch-artifact plus loaded-MVID identity with drift detection, not a
claim that arbitrary in-memory assembly bytes were hashed.

## 3. Phase 1 — truthful terminal artifacts

- `GameObservation` and `MatchObservationResponse` carry explicit
  `unavailable` / `observation_unavailable` and error fields.
- A terminal serializer failure publishes an unavailable snapshot for both
  players; it can never look like a real zero-unit/zero-building economy.
- A shared validator checks exact roster, terminal tick, wrapper/inner
  done/tick/result/technical consistency, draw, victory/elimination,
  world-game-over, truncation and technical semantics.
- Accepted nonempty submissions are reconciled against execution receipts;
  terminal pending batches receive explicit `cancelled` receipts.
- Sync fallback logging records proposed, attempted and actual accepted request
  identities separately. The success of a receipt RPC alone is not completeness.

Live regressions:

```text
unavailable snapshots: fairness smoke
reversed win/lose:      both-runner terminal tests
both-win/both-lose:     result-matrix tests
missing receipt:        both-runner receipt tests
cancelled pending:      C# MatchCancelledReceiptTest
fallback audit:         sync no-op identity test + live step logs
```

## 4. Phase 2 — lifecycle and synchronous execution

- Match RPCs enter an explicit active-operation guard; `BeginClose` rejects new
  work; `Stop` joins the clock and drains active work; aborted snapshots are
  published unavailable without serializing game state.
- `DestroySession` is serialized, idempotent, and cannot fall through to legacy
  disposal while a match is closing. Initialization rollback covers every
  allocation stage; a failed match is not registered before `Start()`.
- Synchronous policies run concurrently from the same frozen tick. Replies use
  one shared wall budget; timeout/error cancels and awaits every policy task and
  aborts technically by default. Model failure no longer silently no-ops;
  `on_failure: noop` is an explicit audited alternative.
- A lost Advance response is retried with the identical request ID. The engine
  caches a started step; partial failure becomes a technical terminal state and
  cannot execute twice.

Live/gate evidence:

```text
lifecycle smoke:      5 cancelled creates + recovery, concurrent double destroy,
                      active advance/destroy, post-destroy recovery: LIFECYCLE_OK
init faults:          after_map_resolve, after_map_load, after_world,
                      before_match_start, after_match_register: all UNAVAILABLE,
                      then clean recovery: INIT_FAULT_SMOKE_OK
sync smoke:           barrier, one decision/tick, idempotency, conflict,
                      checkpoint stability, real-time isolation: SYNC_SMOKE_OK
policy timeout:       bounded abort regression
policy failure:       model-failure run ends player_error at tick 27
double destroy:       concurrent destroy test + C# operation-drain tests
```

## 5. Phase 3 — observer and ingress boundaries

- Entity lists, spatial density and targetability use observer-relative
  apparent owner/type for disguised actors. The Cnc `Disguise` trait exposes
  its apparent actor info via `IEffectiveOwner`; a spy disguised as the viewer
  is absent from entities and enemy density, and cannot be targeted as an enemy.
- Request shape/size checks run before the shared match lock. Real-time cached
  retries consume the token bucket. Synchronous play permits exactly one
  distinct accepted decision per player per tick; rejected proposals do not
  count, allowing the explicitly audited empty fallback.
- `AdvanceMatch` rejects invalid budgets IDs/ticks before locking. Its step cache
  has a 16 MiB byte budget and retains compact identity tombstones on eviction;
  retries get `step_result_expired` or the original result, never re-execution.
  Tombstone exhaustion is bounded and explicitly rejected.
- Flood predeclared gates: 300 malformed requests must complete without
  blocking the opponent; cached retries must consume budget; sync duplicates
  must reject without deadlock.

```text
cloak smoke:     CLOAK_VISIBILITY_OK
disguise smoke:  visible-before=true, post-disguise entities=[], density=0:
                 DISGUISE_VISIBILITY_OK
ingress smoke:   300 malformed in 0.03s, opponent observation 0.001s,
                 clock progressed, cached retries rate-limited:
                 INGRESS_SMOKE_OK
cache test:      byte budget + eviction tombstones: passed
```

## 6. Phase 4 — replay equivalence and identity

- Every match records canonical `m6-state-v1` checkpoints: tick, engine sync
  hash, sorted actor ID/type/true and effective owner/location/health/dead/in-
  world, and player outcome/cash/resources/capacity.
- Live checkpoint capture is performed on the owning simulation path. Replay
  capture uses a `World.PostTick` hook on the simulation thread, not a poller.
- `scripts/play_replay.py --checkpoints` compares every expected tick and fails
  on a mismatch. `scripts/verify_replay.py` writes a `replay_verification.json`
  sidecar with separate structural, playback and state-equivalence statuses.
- 18 final runs (six controlled side-swaps, six model-side runs, pure/pure,
  demo, model failure, draw, wall and decision limits) all report:

```text
replay_structural=true replay_playback=true replay_state_equivalent=true
```

Negative evidence:

```text
altered draw order: one Surrender subject changed in the .orarep at unchanged
length/duration -> REPLAY_REACHED_FINAL_TICK=25 then REPLAY_STATE_MISMATCH
tampered checkpoint hash: playback reached tick 25, REPLAY_STATE_MISMATCH
missing checkpoint file: REPLAY_CHECKPOINTS_MISSING
missing evidence is unvalidated, never accepted as equivalent
```

## 7. Phase 5 — controlled acceptance matrix

Configurations are checked into `examples/m6-acceptance/`. The elimination
matrix uses the same map/rules and identical attacker/defender scripts for every
seed, swapping only the player role.

### 7.1 Natural elimination / victory side-swap

| Attacker | Seed | Tick | Reason | Winner | Run |
|---|---:|---:|---|---|---|
| Multi0 | 101 | 4105 | elimination | Multi0 | `~/.openra-rl/matches/20261202-011306-204d36` |
| Multi1 | 101 | 7150 | victory | Multi1 | `~/.openra-rl/matches/20261202-011312-e59af0` |
| Multi0 | 202 | 4990 | elimination | Multi0 | `~/.openra-rl/matches/20261202-011321-e38a75` |
| Multi1 | 202 | 6301 | victory | Multi1 | `~/.openra-rl/matches/20261202-011327-e03749` |
| Multi0 | 303 | 4110 | elimination | Multi0 | `~/.openra-rl/matches/20261202-011335-fde728` |
| Multi1 | 303 | 7701 | victory | Multi1 | `~/.openra-rl/matches/20261202-011341-bf85f1` |

All six have `artifacts_complete=true`, complete snapshots/receipts, checkpoints
(821/1430/998/1261/822/1541) and state-equivalent replay sidecars. The attacker
is an explicitly labeled script; this validates the referee and terminal
pipeline, not pure-LLM strategic capability.

### 7.2 Draw

`~/.openra-rl/matches/20261202-011728-496ac3` is a deterministic simultaneous
terminal draw from two scripted surrenders at tick 20. Final tick 25, no winner,
both results `draw`, complete artifacts, five checkpoints, replay state-equal.
It is a simultaneous-surrenders fixture, not a simultaneous-destruction fixture;
the engine outcome rules also have a C# both-lost draw test.

### 7.3 Limits and technical exits

| Case | Tick | Result | Run |
|---|---:|---|---|
| wall timeout | 27 | technical; winner/result empty; snapshots explicitly unavailable; receipts complete | `~/.openra-rl/matches/20261202-011731-f94d9b` |
| decision limit | 26 | technical; winner/result empty; snapshots explicitly unavailable; receipts complete | `~/.openra-rl/matches/20261202-011734-0193a2` |
| model failure | 26 | `player_error`; technical; no silent no-op | `~/.openra-rl/matches/20261202-011724-d002e1` |

Technical exits correctly have `artifacts_complete=false` because state
snapshots are unavailable; their state/replay/receipt forensic evidence is
retained and replay-verified. Tick limits are never wins.

### 7.4 Local Qwen matrix

Both player slots are exercised as pure Qwen against the scripted opponent for
seeds 101/202/303. All runs are 600-tick truncations; this is model behavior,
not an infrastructure failure.

| Run | Qwen side | Tick | Decisions | Injected | Artifact |
|---|---|---:|---|---:|---|
| pure 101 q0 | Multi0 | 600 | 120/120 | 0 | `~/.openra-rl/matches/20261202-011349-8392d7` |
| pure 101 q1 | Multi1 | 600 | 120/120 | 0 | `~/.openra-rl/matches/20261202-011416-534541` |
| pure 202 q0 | Multi0 | 600 | 109/120 | 0 | `~/.openra-rl/matches/20261202-011443-9c213b` |
| pure 202 q1 | Multi1 | 600 | 120/74 | 0 | `~/.openra-rl/matches/20261202-011510-2ef290` |
| pure 303 q0 | Multi0 | 600 | 112/120 | 0 | `~/.openra-rl/matches/20261202-011537-a50c80` |
| pure 303 q1 | Multi1 | 600 | 120/106 | 0 | `~/.openra-rl/matches/20261202-011603-6a54f2` |
| pure/pure | both | 600 | 83/98 | 0 | `~/.openra-rl/matches/20261202-011630-ae6774` |
| demo | both | 600 | 95/74 | 0 | `~/.openra-rl/matches/20261202-011657-df67d1` |

The pure runs had no strategy injection and did not build an army/finish a
game. The demo run did not trigger its nudge; the positive audit test
`test_demo_attack_nudge_is_audited_as_injected` verifies six injected commands
when the nudge condition is met. No model win is claimed.

## 8. Reproduction

```bash
# Build/tests
cd OpenRA && PATH=$HOME/.dotnet:$PATH make
cd .. && /home/aaron/miniconda3/envs/openra/bin/python -m pytest -q
cd OpenRA && TZ=UTC PATH=$HOME/.dotnet:$PATH \
  dotnet test OpenRA.Test/OpenRA.Test.csproj --no-build
cd ..

# Smokes (daemon on :9999, Qwen on :8000)
for s in smoke_match_m6 smoke_match_fairness smoke_match_surrender \
         smoke_match_lifecycle smoke_match_sync smoke_match_cloak \
         smoke_match_disguise smoke_match_ingress smoke_match_draw; do
  /home/aaron/miniconda3/envs/openra/bin/python scripts/$s.py
done
/home/aaron/miniconda3/envs/openra/bin/python scripts/smoke_match_init_faults.py

# Controlled matrix
for seed in 101 202 303; do for side in 0 1; do
  ./scripts/run_agent_vs_agent.sh \
    --config examples/m6-acceptance/elimination-seed${seed}-attacker${side}.yaml
done; done

# Replay state verification for a run directory
/home/aaron/miniconda3/envs/openra/bin/python scripts/verify_replay.py \
  ~/.openra-rl/matches/20261202-011306-204d36
```

Logs for this acceptance are in
`/tmp/opencode/openra-m6-signoff-review-20261202/`.

## 9. Scope and honest limitations

- M6 supports exactly two external players; free-for-all is out of scope.
- Event interrupts (`enemy_spotted`, `under_attack`) and rendered replay
  presentation remain out of scope.
- The elimination/draw fixtures use explicitly labeled script asymmetries and
  public spawns; they validate the referee, lifecycle and terminal pipeline,
  not pure model skill.
- The draw fixture is simultaneous surrender, not simultaneous destruction.
- Replay equivalence is checked at captured ticks (opening force structure,
  command effects, periodic progress and terminal tick), not every simulation
  tick. The negative altered-order test proves the comparator fails closed.
- Build identity is launch-file hash plus loaded MVID and drift detection, not
  a portable attestation of all in-memory assembly bytes.
- Pure Qwen did not build an army or win in the 600-tick window; no prompt
  tuning was claimed as a result.
- All changes remain uncommitted; unrelated JEPA/commander/single-agent work and
  historical arms-length artifacts were preserved.

## 10. Post-review remediation acceptance (2026-12-02)

Status: **Pass for the two-player stability gates; R10-R16 closed.**
Residual scenario coverage limits are explicit in section 10.7; no model-skill
claim is made.

### 10.1 Final build and tests

```text
cd OpenRA
PATH=$HOME/.dotnet:$PATH make clean
PATH=$HOME/.dotnet:$PATH make
0 warnings, 0 errors
OpenRA.Mods.Common.dll SHA-256
D0BD3B13278F319F3CC325F7D14FC7430894D910891679FB1072146DA0C38974

Python: 744 passed, 2 skipped
Engine: 496 passed, 2 skipped, 0 failed
PROTO_SYNCED
DIFF_CHECK_OK
```

Logs: `/tmp/opencode/openra-m6-signoff-review-20261202/final-clean.log`,
`final-build.log`, `FINAL_REMEDIATION_pytest.log` and
`FINAL_REMEDIATION_dotnet.log`.

### 10.2 Review closure

| Finding | Resolution | Regression/evidence |
|---|---|---|
| R10 inner/outer result mismatch | both results retained and compared | `validation.py`; `test_result_validation_rejects_inner_outer_result_mismatch`; `test_result_validation_rejects_missing_inner_result_field` |
| R11 non-truncated tick_limit | explicit truth-table rejection | `tick_limit_not_truncated`; `test_result_validation_rejects_non_truncated_tick_limit` |
| R12 partial/empty/versioned checkpoints | strict manifest, declared set, terminal and version checks; exact observed set | `load_checkpoint_manifest`; `FINAL_NEGATIVE_subset.log`, `FINAL_NEGATIVE_empty.log`, `FINAL_NEGATIVE_tamper.log` |
| R13 unbounded policy cancellation | bounded cooperative cancel and immediate peer cancel on policy failure | `task_cleanup.py`; `test_sync_policy_that_ignores_first_cancel_is_bounded`; `test_sync_policy_failure_cancels_peer_without_consuming_full_budget` |
| R14 stale/unbound verification sidecar | every attempt atomically writes a versioned sidecar with input hashes and provenance; missing replay overwrites old success | `verify_replay.py`; `FINAL_NEGATIVE_missing.log`; `test_verify_replay_overwrites_stale_sidecar_when_replay_is_missing` |
| R15 ingress measured after load | sustained 30 s real-time load overlapped with 100 probes; concurrent synchronous flood with probes | `FINAL_smoke_match_ingress.log`; `OPPONENT_PROGRESS_DURING_FLOOD_OK`/`SYNC_FLOOD_OVERLAP_ACTIVE_OK` |
| R16 lifecycle race/ownership | mutation admission closed on Abort; terminal reads remain available; bounded drain; direct abort long-poll and deterministic C# tests | `MatchShutdownTest.AbortRejectsMutationsButAllowsTerminalReads`; `FINAL_smoke_match_lifecycle.log` (`active abort ... stopped=True ... 0.00s`) |

The cancellation contract is cooperative with a bounded `cancel_grace_s`
(default 1 s) and explicit `policy_cleanup_timeout`/`cleanup_incomplete` audit.
It does not claim to force-kill an arbitrary Python coroutine; that would need a
worker/process boundary.

### 10.3 Controlled side-swap matrix

Same map/rules, identical scripts, only the attacker role swapped.

| Seed | Attacker | Tick | Reason | Winner | Run |
|---:|---|---:|---|---|---|
| 101 | Multi0 | 4105 | elimination | Multi0 | `~/.openra-rl/matches/20261202-020537-f91e38` |
| 101 | Multi1 | 7150 | victory | Multi1 | `~/.openra-rl/matches/20261202-020542-9641d3` |
| 202 | Multi0 | 4990 | elimination | Multi0 | `~/.openra-rl/matches/20261202-020551-e52e00` |
| 202 | Multi1 | 6301 | victory | Multi1 | `~/.openra-rl/matches/20261202-020557-524368` |
| 303 | Multi0 | 4110 | elimination | Multi0 | `~/.openra-rl/matches/20261202-020605-fe85ea` |
| 303 | Multi1 | 7701 | victory | Multi1 | `~/.openra-rl/matches/20261202-020611-dd16d5` |

All six report `verification_status=pass`, structural/playback/state true,
`checkpoint_manifest_ok=true`, declared=actual checkpoint count, and
`provenance_ok=true`. The v2 contract records opening, periodic and terminal
checkpoints where the replay hook can reproduce them.

### 10.4 Draw and technical exits

- Draw: `~/.openra-rl/matches/20261202-155435-fd72ce` (tick 25, both draw,
  five checkpoints, verification pass). This remains a simultaneous-surrender
  fixture; the engine both-lost outcome is covered by
  `MatchOutcomeRulesTest.DrawWhenBothPlayersLost`.
- Wall timeout: `~/.openra-rl/matches/20261202-020808-5bdf27` (tick 289,
  technical, unavailable snapshots, replay verification pass).
- Decision limit: `~/.openra-rl/matches/20261202-020812-22a3fa` (tick 5,
  technical, unavailable snapshots, replay verification pass).
- Model failure: `~/.openra-rl/matches/20261202-020814-4d7df8` (tick 27,
  `player_error`, technical, unavailable snapshots, replay verification pass).

Technical exits keep `artifacts_complete=false` because terminal snapshots are
unavailable; their forensic replay/checkpoint evidence is still verified.
The first real-time tick-0 checkpoint was removed because replay PostTick cannot
reproduce the pre-simulation state; v2 starts at the first advanced tick.

### 10.5 Model runs

The historical matrix below used `qwen3.6-35b-a3b` while that model was served
on `:8000`; all are 600-tick `tick_limit` truncations with zero strategy
injection and no model win.

| Run | Side/case | Tick | Decisions | Injected |
|---|---|---:|---|---:|
| `20261202-022036-513080` | pure seed101 qwen0 | 600 | 104/120 | 0 |
| `20261202-022121-587d22` | pure seed101 qwen1 | 600 | 120/115 | 0 |
| `20261202-022148-64ed64` | pure seed202 qwen0 | 600 | 120/120 | 0 |
| `20261202-022215-3bb3f1` | pure seed202 qwen1 | 600 | 120/109 | 0 |
| `20261202-022242-f729a5` | pure seed303 qwen0 | 600 | 97/120 | 0 |
| `20261202-022309-52de67` | pure seed303 qwen1 | 600 | 120/111 | 0 |
| `20261202-022335-0e7ccf` | pure/pure | 600 | 85/58 | 0 |
| `20261202-022402-658f3e` | demo | 600 | 90/91 | 0 |

All eight model runs pass replay verification. The demo live run did not meet
the nudge condition; the positive injection audit remains the unit test
`test_demo_attack_nudge_is_audited_as_injected` (six injected commands). A
separate 4B smoke was run after the endpoint changed:

`~/.openra-rl/matches/20261202-155830-832f41` (config: `examples/m6-acceptance/model-4b-smoke.yaml`): `qwen3.5-4b`, 300-tick
tick_limit, 60/60 decisions, raw/injected `1/0`, replay verification pass.
It is a plumbing smoke only and is not comparable to the 35B matrix.

### 10.6 Negative evidence

```text
subset + wrong version: exit 1, state false, declared 5/actual 1
empty checkpoint file:  exit 1, REPLAY_CHECKPOINT_MANIFEST_INVALID
tampered hash:          exit 1, playback/state failure
missing replay:         exit 1, sidecar overwritten as fail/unavailable
```

Logs: `FINAL_NEGATIVE_subset.log`, `FINAL_NEGATIVE_empty.log`,
`FINAL_NEGATIVE_tamper.log`, `FINAL_NEGATIVE_missing.log`.

### 10.7 Remaining limitations

- No live simultaneous-destruction fixture was added; the live draw remains
  surrender, while the engine both-lost rule has a unit test.
- No live demo audit-positive fixture was added; only the unit-level injection
  audit is positive.
- The live active advance/destroy path still uses a best-effort race window;
  deterministic operation-drain tests and the direct Abort long-poll live test
  cover the ownership boundary, but not every interleaving.
- Cloak/disguise hidden and disguised states are live-tested; a complete
  detected/re-hidden/reveal transition matrix is not claimed.
- Replay state equivalence covers the recorded opening/periodic/terminal ticks,
  not every simulation tick; the v2 manifest now fails closed on deletion,
  duplication, version mismatch and tampering.
- Build identity remains launch artifact hash + loaded MVID + drift detection,
  not attestation of every in-memory byte.
- The current `:8000` service is `qwen3.5-4b`; the 35B matrix is historical.
  No 35B/4B capability comparison is claimed.
- All changes remain uncommitted; unrelated JEPA/commander/single-agent and
  historical `Connection.cs` work were preserved.
