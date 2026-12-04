# M6 Sign-off Review — 2026-12-02

## Verdict

**Resolved in the final stabilization acceptance.** The findings below remain
the original review record. All R1-R9 items now have implementation,
regression and/or live evidence in `docs/agent-vs-agent-m6-acceptance.md`;
the final verdict is recorded there. The text below is the historical
“Request changes” snapshot, not the current status.

**Request changes (historical).** The implementation and recorded happy-path runs are real,
but “all phases complete”, “F1-F9 closed” and “no correctness blocker” are not
supported. This review finds five P1 issue groups and four P2 issue groups.
Passing existing tests does not cover the counterexamples below.

Scope: current dirty root checkout and local OpenRA submodule; not a clean
M6-only commit. No production code, daemon, model service or historical match
artifact was changed. Only review/status/plan documentation was edited. Probes
were added under `/tmp/opencode/openra-m6-signoff-review-20261202/`.

Evidence labels distinguish isolated reproduction, source-confirmed paths and
missing acceptance evidence. An isolated probe is not a live-World race test.

## Findings

### R1 — P1: Shutdown does not establish exclusive disposal ownership

**Isolated reproduction + source-confirmed disposal paths.**
`OpenRA/OpenRA.Mods.Common/Traits/Player/RLMatchCoordinator.cs:1031-1093`:
`Stop()` joins only `clockThread`, which is null for synchronous matches
(`:351-354`). It therefore returns true while an `AdvanceSynchronous()` RPC can
still own `sync` and use the World (`:917-993`). If Abort cannot acquire that
lock in two seconds, it proceeds to Stop and can report success anyway.
`RLSessionManager.cs:319-335,382-402` then permits World disposal.

Reflection probe against the built assembly, with a task holding the real
match mutex and no clock thread (no real World constructed):

```text
STOP_WITHOUT_CLOCK_WHILE_OPERATION_HOLDS_MATCH_LOCK=True; OPERATION_STILL_RUNNING=True
```

There are two related source-confirmed gaps:

- `Abort()` limits lock acquisition but calls `PublishLocked()` after acquiring
  it (`:1041-1045`). A blocked serializer is not bounded by that lock timeout.
- Two concurrent `DestroySession()` calls can diverge: after the first removes
  `Matches[sessionId]` but before it finishes Abort/quarantine, the second can
  fall through to legacy `SessionStates.TryRemove` and dispose resources
  (`RLSessionManager.cs:319-375`). A single finalizer/closing owner is absent.

**Required:** shared active-operation ownership for real-time and synchronous
work; atomically transition to closing before removal; drain or quarantine
all owners; exactly one finalizer. Never equate “no clock thread” with “safe
to dispose”. Add deterministic concurrent destroy/advance/init tests.

### R2 — P1: Unavailable terminal observations are certified as complete

**Isolated reproduction + source-confirmed engine producer.**
`RLMatchCoordinator.cs:601-619` replaces both observations with messages
containing only tick/done/result/episode ID after serialization fails. This
fixes stale mixed publication, but there is no availability/error marker.
`openra_env/multi_agent/runner.py:424-481` and
`openra_env/multi_agent/sync_runner.py:398-445` accept those messages as complete
snapshots because their terminal wrappers match. Default/empty fields then
look like a real zero-unit/zero-building economy in the summary.

```text
MatchRunner:            empty_failure_snapshots_complete=true
SynchronousMatchRunner: empty_failure_snapshots_complete=true
```

**Required:** explicit snapshot availability/error in the protocol and saved
artifacts. Both collectors must reject unavailable snapshots as complete.
Keep technical termination separate from competitive results; distinguish
complete forensic error records from complete game-state snapshots.

### R3 — P1: Final results are checked individually, not against the winner

**Isolated reproduction.** `runner.py:413-422,459-467` only checks that a
competitive winner is nonempty and that each result belongs to `{win, lose}`.
The synchronous collector repeats this logic (`sync_runner.py:428-440`). A
state with `winner=Multi0`, `Multi0.result=lose`, `Multi1.result=win` passes both
collectors and `_result_semantics_valid`.

```text
Both runners: reversed_win_lose_snapshots_complete=true
Both runners: reversed_win_lose_result_semantics_valid=true
```

**Required:** validate a two-player result matrix against the selected roster,
winner, reason, truncated and technical flags. Include reversed results,
both-win/both-lose, unknown winner, draw and world-game-over cases. Currently
`world_game_over` may pass the state check without a winner but its draw
snapshots fail the collectors; settle that contract explicitly.

### R4 — P1: Synchronous execution lacks an end-to-end failure/time contract

**Source-confirmed; policy stall and audit mismatch isolated-reproduced.**
`RLBridgeService.cs:362-370` calls `AdvanceSynchronous()` directly without
`context.CancellationToken`. `RLMatchCoordinator.cs:966-992` advances under
the lock without a surrounding step-failure/partial-progress contract; an
exception can occur after actions/ticks but before caching a response.

`sync_runner.py:146-181` checks the wall deadline only between steps and then
awaits player policies sequentially, without a remaining-budget timeout.
A stalled first policy prevents the second from deciding and bypasses the
configured wall-time termination. A one-second budget required an external
1.2-second watchdog to cancel the fake runner; no engine abort was requested.
This is an injected policy stall, not an observed Qwen outage. The client
AdvanceMatch timeout is independently 120 seconds (`client.py:159-177`).

There is also a **P2 audit defect** in `sync_runner.py:183-215`: after rejection,
the runner submits `request_id + '-noop'` and empty commands, but logs the old
ID and rejected commands with the fallback's accepted response. Probe output:

```text
request_id_mismatch=true; commands_mismatch=true
```

**Required:** decide concurrently from the same frozen tick, enforce remaining
wall/decision budgets, cancel/await all tasks, define pre-start cancellation vs
already-started step completion/retry semantics, and record the actual accepted
submission separately from the original proposal. Make partial failure terminal
and retry-safe rather than silently treating it as a never-executed step.

### R5 — P1: Cloak filtering does not implement disguise-safe observations

**Source-confirmed; no live disguised-spy scenario run in this review.**
`ObservationSerializer.cs:219-255,350-360` classifies by real `actor.Owner`
and serializes real `actor.Info.Name` and owner. `Actor.cs:520-527` checks
visibility modifiers, not apparent identity. The RA spy uses Disguise
(`mods/ra/rules/infantry.yaml:326-352`); `OpenRA.Mods.Cnc/Traits/Disguise.cs:103-111`
implements effective owner/actor identity, not `IVisibilityModifier`.
The native tooltip uses its apparent owner (`:41-50`). Thus an otherwise
visible disguised enemy is not made observation-safe by CanBeViewedByPlayer:
the API can disclose its true enemy affiliation/type. Spatial enemy channels
also classify by real ownership (`ObservationSerializer.cs:503-530`).

**Required:** define observer-relative apparent identity/relationship and apply
it to entity lists, spatial classification and relevant target semantics.
Verify cloak undetected → detected → hidden and disguise/reveal transitions
in a real serializer fixture. `smoke_match_cloak.py` currently checks only
one undetected-cloak endpoint, not these transitions or disguise.

### R6 — P2: “Pre-lock limits” and “barrier-paced ingress” claims are false

**Source-confirmed.** `RLMatchCoordinator.cs:748,762-775`: shape validation
is inside `lock(sync)`, despite the comment/report; token consumption is only
for real-time mode. A barrier gates advancement, not repeated RPC ingress or
multiple distinct action submissions at the same tick. Advance retries also
clone cached observations without an ingress budget (`:932-937`). This leaves
lock contention/CPU work unbounded by the advertised synchronous pacing.

The step cache retains full two-player observations for up to 20,000 steps
(`:231,268,1003-1006`), with no byte budget. The recorded Singles snapshot has
217,728 raw spatial bytes per player. At 20,000 steps, spatial payloads alone
could occupy about 8.1 GiB, before protobuf/object overhead. This is a
source-based upper-capacity estimate, not a measured RSS result.

**Required:** shape/size checks before shared locking, bounded per-player and
per-session ingress for fresh/cached/invalid calls, explicit per-tick decision
semantics, and byte-aware replayable step retention. Do not naively evict IDs
and thereby permit duplicate execution. Test opponent service under flood.

### R7 — P2: Replay tick completion is not state equivalence

**Source-confirmed + missing evidence.**
`runner.py:318-335` and `sync_runner.py:307-315` set `replay_validated` from
structural validation only. `scripts/play_replay.py` checks exit status and a
final-tick marker. `BlankLoadScreen.cs:35-65` emits that marker from a watcher;
neither path compares live/replay actor state, economy, RNG or a deterministic
checksum. Logged successful playback remains valid evidence of playback to a
tick, not of equivalent simulation state or every command's effect.

**Required:** versioned exact-tick live/replay checkpoints and a comparator;
separate structural/playback/state-equivalence statuses. Include a negative
test with an altered order and unchanged replay duration, and fail on missing
checkpoints. Do not overwrite historical manifests to manufacture validation.

### R8 — P2: Provenance hashes disk paths, not a verified loaded build

**Source-confirmed.** `RLBridgeService.cs:31-42` lazily hashes
`typeof(RLBridgeService).Assembly.Location`. A file replaced after loading
need not represent the loaded assembly; reading it lazily is not attestation
of loaded bytes. `runner.py:65-89` records commits, at most 200 dirty-status
entries and two disk hashes, but no dirty/untracked content manifest or
resolved map/rules content hash. `{DEV_VERSION}` does not repair that gap.

**Required:** an immutable launch/build manifest tied to loaded module identity
(including MVID and validated artifacts), source-content hashes including
relevant untracked assets, and resolved map/rules/dependency hashes. Test file
replacement and map/rules changes. Label the existing field as a disk hash
until that stronger contract is implemented.

### R9 — P2: Scenario evidence is narrower than the completion declaration

**Artifact audit + missing acceptance evidence.** The eight cited match
directories and replays exist, and their tick/reason/build fields match the
report. That does not close R1-R8 or establish unrun cases:

- The two natural wins use different maps/seeds/defender settings; they are
  useful individual referee tests, not a controlled side-swap experiment.
- Five create timeouts followed by recovery do not inject every initialization
  boundary or prove absence of double-disposal/leaks under concurrent destroy.
- No demonstrated simultaneous-destruction draw, flood-versus-opponent service,
  stalled/failed-model recovery or matched repeated model side-swap matrix.
- Demo `injected=0` is not a positive test of the injection/audit path.
- All three 600-tick Qwen runs are truncations with no army, not evidence of
  competitive competence; the original report is correctly candid about this.

**Required:** a scenario ledger with configuration hashes, expected assertions,
artifact paths and pass/fail/not-run status. Failed/unrun cases must remain
visible instead of becoming “scope limitations” after the fact.

## What is verified and retained

- Historical review-time Python run: **721 passed, 2 skipped** (6.93 s).
  Final acceptance is 734 passed, 2 skipped.
- Historical review-time engine test using existing binaries, `TZ=UTC`,
  `--no-build`: **491 passed, 2 skipped, 0 failed**. Final acceptance is 495
  passed, 2 skipped after the clean build.
- Existing final build log reports 0 warnings/0 errors; this is prior evidence,
  not a new build. The isolated reflection-probe project emitted MSB3277
  dependency-version warnings; these are not engine-build warnings.
- Eight saved matches were audited, including natural elimination at 8225,
  the independent Multi1 victory at 6799, synchronous truncation at 500,
  technical exits at 26 and the three Qwen truncations at 600.
- Existing playback logs contain the reported final-tick markers. They were
  inspected, not rerun. No new real match or model inference was run here.
- Length-delimited request fingerprint and zero-history fixes remain useful;
  staged two-player publication addresses the original stale-payload problem,
  but does not establish snapshot availability/completeness.

## Original F1-F9 status after this review

| Finding | Current assessment |
|---|---|
| F1 visibility | Cloak endpoint fixed/tested; disguise identity still open (R5) |
| F2 initialization | Local rollback improved; concurrent ownership/fault gates open (R1/R9) |
| F3 bounded shutdown | Real-time join improved; Abort/synchronous disposal open (R1) |
| F4 finalization | Terminal confirmation improved; availability/result matrix open (R2/R3) |
| F5 atomic publication | Staging implemented; empty-fallback completeness open (R2) |
| F6 replay | Frame fix and tick playback evidenced; state equivalence unverified (R7) |
| F7 ingress | Real-time token checks improved; pre-lock/synchronous claims open (R6) |
| F8 identity | Length-delimited helper regression passes; sync partial-step retry open (R4) |
| F9 history | Zero-history regression passes; no new history blocker found |

## Resolution summary

- R1: active-operation guards, closing ownership, bounded Abort and serialized
  destroy; lifecycle/double-destroy/init-fault/in-flight smokes pass.
- R2: explicit unavailable snapshots; both runners reject them as complete.
- R3: shared exact roster/winner/result-matrix validation, including draw and
  technical/truncated exits.
- R4: concurrent sync decisions, shared wall budget, cancellation/partial-failure
  handling, identical-ID retry, failed-policy technical abort.
- R5: disguise apparent owner/type in entities, tensor and target checks; live
  disguise smoke passes.
- R6: pre-lock shape checks, one sync decision per tick, cached-retry budget,
  byte-bounded step cache with tombstones; flood and cache tests pass.
- R7: canonical state checkpoints, state-equivalent playback for 18 final runs,
  altered-order/tampered/missing-checkpoint negative evidence.
- R8: launch hash + MVID + drift detection + source/rules/map manifests; binary
  drift test observed stable=false and restored stable=true.
- R9: six controlled side-swaps, simultaneous draw, limits, init faults,
  ingress, fairness and model matrices in the acceptance report.

The active next plan has been executed; see
`docs/agent-vs-agent-m6-signoff-plan-20261202.md`.

## Reproduction and next action

```bash
/home/aaron/miniconda3/envs/openra/bin/python /tmp/opencode/openra-m6-signoff-review-20261202/probe.py
PATH="$HOME/.dotnet:$PATH" dotnet run --project /tmp/opencode/openra-m6-signoff-review-20261202/csharp/Probe.csproj
/home/aaron/miniconda3/envs/openra/bin/python -m pytest -q
TZ=UTC PATH="$HOME/.dotnet:$PATH" dotnet test OpenRA/OpenRA.Test/OpenRA.Test.csproj --no-build
```

Logs and the eight-run audit JSON are in the probe directory. Use
`docs/agent-vs-agent-m6-signoff-plan-20261202.md` as the next implementation
plan. This review does not authorize a production rewrite or commit.
