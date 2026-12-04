# M6 Follow-up Review — 2026-12-02

> **Resolution (2026-12-02): closed after the five-phase stabilization.**
> The findings below remain the historical review record. Residual R1-R9 were
> implemented and verified; see `docs/agent-vs-agent-m6-signoff-review-20261202.md`
> for the closure matrix, `docs/agent-vs-agent-m6-signoff-plan-20261202.md` for
> the executed gates and `docs/agent-vs-agent-m6-acceptance.md` for final paths.

## Verdict at review time

**Request changes.** The shared-World real-time happy path is implemented and
the reported regression counts are reproducible, but fair observations,
transactional lifecycle, terminal artifacts and replay fidelity still have
correctness gaps. M6 is not ready for an unconditional acceptance sign-off.

This is a review of the current uncommitted root repository and local OpenRA
submodule, not a review of a clean M6-only commit. Existing single-agent,
JEPA, commander and `Connection.cs` work must not be reverted or indiscriminately
included in a future M6 commit. Findings describe current behavior, not an
unsupported claim about which historical change introduced each defect.

No production code was changed, no daemon was restarted/killed, and no new
model inference or full game was run during this review. Only review/plan
documentation and isolated probes under `/tmp/opencode/` were added.

Evidence levels:

- **Reproduced:** isolated execution against current Python code or built C#
  assemblies; not necessarily a live RPC or full-World reproduction.
- **Source-confirmed:** an explicit current-code path; the corresponding engine
  fault/scenario was not executed and must become a regression test.

## Findings, ordered by priority

### F1 — P1: Spatial observations still reveal undetected actors

**Source-confirmed.**
`OpenRA/OpenRA.Mods.Common/Traits/Player/ObservationSerializer.cs:528-533`
uses only `shroud.IsVisible(actor.CenterPosition)` for enemy density. In
contrast, entity serialization at `:239-241` also requires
`actor.CanBeViewedByPlayer(player)`. An undetected cloaked actor on visible
terrain is therefore absent from the entity list but present in spatial
channels 7/8, even with `fair_observation=true`.

The existing fairness tests exercise a boolean helper, not this tensor call
site. The default LLM compactor does not send the tensor to Qwen, so this is an
environment/API fairness defect, not evidence that the recorded Qwen prompt
contained cloaked positions.

**Required:** one shared visibility decision for entities, tensor and actor
targeting, plus a real serializer fixture with an undetected/detected cloaked
actor. Audit disguise separately; cloak visibility alone does not establish
disguise correctness.

### F2 — P1: Create cancellation is not transactional

**Source-confirmed; no timed engine cancellation injection performed.**
`OpenRA/OpenRA.Mods.Common/Traits/Player/RLSessionManager.cs:510-550`
allocates an OrderManager, World and recorder before publishing them in
`SessionStates` at `:556`. Cancellation at `:550`, or an exception in World
construction/LoadComplete, reaches cleanup that only knows registered objects
(`:364-388`). Locally owned resources are not protected by a `finally`.

Additionally, `Matches[sessionId] = match` at `:610` precedes `match.Start()` at
`:623`. DestroySession can remove/dispose a registered-but-not-started match
between the cancellation check and Start. There is no initialization-worker
join or ownership handoff preventing a later Start on disposed resources.

**Required:** explicit initializing/ready/stopping/disposed ownership states,
local resource rollback until an atomic ready handoff, and cancellation that
waits for the init owner to finish before destruction. Reset
`ExternalBotBridge.NextSessionId` in a `finally`, including constructor errors.

### F3 — P1: The advertised shutdown timeout is behind an unbounded lock

**Reproduced on the actual MatchState.Stop method, using an isolated object.**
`OpenRA/OpenRA.Mods.Common/Traits/Player/RLMatchCoordinator.cs:837-850`
acquires `sync` before signaling stop and reaching the 10-second Join.
Tick/serialization/action work holds the same lock. If that work stalls,
Stop/Abort can block indefinitely before the Join timeout begins.

Probe output while holding the match mutex:

```text
STOP_RETURNED_WITHIN_11S_WHILE_TICK_LOCK_HELD=False
STOP_AFTER_LOCK_RELEASE=True
```

DestroySession also removes the match before confirmed termination and, on a
failed stop, removes SessionStates/deactivates bridges before retaining the
World (`RLSessionManager.cs:290-311`). Retention avoids disposal but provides
no registered retry/reaper path.

**Required:** signal cancellation without the tick lock; bound total shutdown
time, not only Join; retain failed-stop sessions in an explicit stopping or
quarantine registry; never dispose/deactivate live worker dependencies early.

### F4 — P1: Runner can finalize a running match and certify incomplete artifacts

**Reproduced with a fake transport and real MatchRunner.**
`openra_env/multi_agent/runner.py:198-199` exits monitoring when both player
tasks finish, including `max_decisions` exhaustion. At `:235` it rejects only
a missing state, not a state with `done=false`. It then collects observations
from a live World and destroys the match after persisting the earlier state.

The completion predicate at `:255-260` checks summary tick equality but not
terminal state, inner-payload consistency, receipt fetch success or replay
availability. It is evaluated before replay copy, while receipt exceptions
are swallowed. The injected receipt failure is independent of the
max-decisions termination defect; both contribute to a false completeness
claim in this probe.

```text
max_decisions=1, both policies stop:
done=False, artifacts_complete=True, abort_called=False
replay_missing=True, receipt_files=0

terminal envelope + nonterminal inner payload:
match done=True, artifacts_complete=True
final_summary.done=True, final.json.done=False
```

Also, `finally` at `:296-318` does not cancel/await player tasks on exceptional
or externally cancelled exits; the normal-path cancellation at `:223-227`
does not protect those exits.

**Required:** define decision-limit semantics explicitly; obtain a confirmed
terminal state before finalization; supervise task failures; cancel/await all
tasks in universal cleanup. Validate envelope/payload tick/done/result and
required persisted files. Keep artifact completeness orthogonal to whether
the match ended competitively or technically, or use separately named flags.

### F5 — P1: Final publication can mix old payloads with a new technical outcome

**Source-confirmed engine path; consumer inconsistency reproduced by F4.**
`OpenRA/OpenRA.Mods.Common/Traits/Player/RLMatchCoordinator.cs:482-512`
publishes each player independently. If one player's final serialization fails
twice, its old payload remains while another player may already have a
competitive terminal payload. The callers at `:325-326` and `:338-339` then
mark the match technical without rebuilding or invalidating those payloads.

`BuildObservationResponseLocked` at `:604-618` combines the retained payload
with new wrapper fields. A response can therefore contain `technical=true`,
empty wrapper result, but a nested `observation.result='win'`; the other
player can retain an older tick or `done=false`. Retrying twice does not make
publication atomic. Abort also ignores the PublishLocked return value.

**Required:** build both snapshots into temporary storage and commit one
terminal revision atomically. On failure expose an explicit unavailable/error
snapshot, never a stale payload labeled current. Test a serializer failing for
only one player, including same-tick failures.

### F6 — P1 for replay acceptance: Recorded frame differs from executed frame

**Reproduced against the actual EchoConnection and an in-memory recorder.**
`OpenRA/OpenRA.Game/Network/Connection.cs:71` records an outgoing order packet
at `frame`, but `:99-100` delivers that same packet to the live OrderManager
at `frame + 1`. ReplayConnection delivers recorded frame numbers directly
(`OpenRA/OpenRA.Game/Network/ReplayConnection.cs`, Receive).

```text
ECHO_RECORDED_FRAME=7; ECHO_DELIVERED_FRAME=8
```

Thus structural validity and matching FinalGameTick do not establish the same
command timeline. The bootstrap empty frame is also not recorded through
this Send hook. No complete replay divergence or rendered playback was
executed in this review; the transport frame mismatch itself is demonstrated.

**Required:** record the effective receive timeline including bootstrap and
define sync/defeat-state recording. Add a renderer-independent replay runner
that advances to a finite endpoint and compares scheduled command frames and
representative state checkpoints. Preserve unrelated existing Connection.cs
changes rather than reverting the file.

### F7 — P2: Expensive request work still precedes the bounds

**Source-confirmed; no flood/load test run against the shared daemon.**
`OpenRA/OpenRA.Mods.Common/Traits/Player/RLMatchCoordinator.cs:627-644`
hashes/stringifies all commands under the tick mutex before the token bucket
and before the 32-command limit (`:664-674`). Cached retries bypass the token
bucket entirely. Request ID and item strings have no application-level
length cap. A rejected oversized request still performs substantial work and
allocates a large string while blocking simulation.

**Required:** cheap count/byte/string-size checks before expensive shared-lock
work; a separate total ingress budget that includes retries; a bounded
canonical payload digest; flood tests measuring opponent service and tick
progress, not merely the count of `rate_limited` responses.

### F8 — P2: Idempotency fingerprint is ambiguous

**Reproduced by calling the actual compiled private Fingerprint method.**
`OpenRA/OpenRA.Mods.Common/Traits/Player/RLMatchCoordinator.cs:785-788`
joins unescaped user-controlled strings with `|` and `;`. These two distinct
protobuf command batches have the same fingerprint:

```text
one NoOp, item_type="x|False|0;NoOp|0|0|0|0|"
two NoOps, item_types=["x", ""]
FINGERPRINT_COLLISION=True; command_counts=1/2
```

NoOp accepts item_type without production validation. Reusing a request ID
with those different payloads cannot reliably produce `request_id_conflict`
and can return a cached result array for a differently sized batch. This is a
payload-identity defect; it is not evidence of duplicate engine execution.

**Required:** length-delimited canonical protobuf encoding plus a digest,
covering all fields defined as semantically relevant by the retry contract.
Add the above collision and changed-field regression cases.

### F9 — P2: Zero history configuration retains the entire conversation

**Reproduced with real LLMPolicy and a stubbed completion function.**
`openra_env/multi_agent/llm.py:255` and `:300-302` slice using a negative limit.
With the valid configuration `max_history_turns=0`, Python's `[-0:]` means
the entire list, not an empty list.

```text
three decisions: request_message_counts=[2, 4, 6]
retained_messages=6
```

This defeats the no-history setting and can grow context and memory throughout
a long match. Handle zero explicitly and test zero/one/multiple turns.

## Additional coverage and provenance issues

- The 17 feature-specific C# cases are pure helper tests; they do not exercise
  the MatchState worker, serializer tensor, lifecycle cancellation or shutdown.
- The repair response in LLMPolicy is parsed but its content/count is not
  reflected faithfully in `raw_content`/`raw_commands` or assistant history.
  Normalization/sanitization removal reasons and command identities are not
  persisted. Improve policy audit trails before capability comparisons.
- Current provenance records HEAD + a dirty boolean. With substantial
  uncommitted/untracked changes this cannot identify the source or the binary
  actually loaded by a reused daemon. Record source manifests, map/rules
  identity, binary hashes and a daemon build handshake.
- Natural elimination, simultaneous-destruction integration, synchronous
  AdvanceMatch, and finite replay playback remain unverified/unimplemented as
  already disclosed. A source fix or helper test is not their acceptance gate.

## Verification performed in this follow-up

Evidence directory: `/tmp/opencode/openra-m6-review-20261202/`.
This is local temporary evidence, not a committed/portable test suite.

```text
/home/aaron/miniconda3/envs/openra/bin/python -m pytest -q
714 passed, 2 skipped in 5.69s; exit 0

PATH=$HOME/.dotnet:$PATH make -C OpenRA
0 warnings, 0 errors; exit 0

TZ=UTC PATH=$HOME/.dotnet:$PATH dotnet test OpenRA/OpenRA.Test/OpenRA.Test.csproj --no-build
481 passed, 2 skipped, 0 failed; exit 0 (also rerun after build)

git diff --check; git -C OpenRA diff --check; protocol byte comparison
all successful
```

Reproduce isolated probes:

```bash
PYTHONPATH=/home/aaron/code/OpenRA-RL \
  /home/aaron/miniconda3/envs/openra/bin/python \
  /tmp/opencode/openra-m6-review-20261202/probes.py
PATH=$HOME/.dotnet:$PATH dotnet run \
  --project /tmp/opencode/openra-m6-review-20261202/csharp/Probe.csproj
```

The temporary standalone C# harness emitted assembly-reference version
warnings but exited 0 and executed its probes. These warnings are not the
production OpenRA build result, which was warning-free.

Logs: `pytest.log`, `build.log`, `dotnet-test.log`, `probes.log`, `probes.json`,
`csharp-probes.log`; assembly hashes: `assembly-sha256.txt`.

The five previously cited match.json files exist and agree with their reported
tick/end_reason and final-summary ticks: 600, 600, 9000, 8000, 51. The 51-tick
technical run has `artifacts_complete=false`. Their existence does not verify
replay execution or the fault paths above; no historical artifact was changed.

The earlier blanket R1-R8 closure is therefore too strong. Reopen fairness
(R1/F1), lifecycle/shutdown (R2/R8/F2-F3), terminal artifacts (R4/F4-F5),
request isolation (R7/F7), payload identity (R3/F8), and replay acceptance
(R8/F6). Keep the already demonstrated happy-path fixes and test results.

Next steps: `docs/agent-vs-agent-m6-next-plan.md`.
