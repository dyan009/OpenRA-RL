# Agent-vs-Agent (M6)

> **Post-review remediation accepted (2026-12-02).** R10-R16 were implemented
> and re-verified against a clean build; the current two-player stability gates
> pass. Residual scenario limits are recorded in section 10.7 of
> `docs/agent-vs-agent-m6-acceptance.md`. See
> `docs/agent-vs-agent-m6-post-acceptance-review-20261202.md` for the review and
> `docs/agent-vs-agent-m6-remediation-plan-20261202.md` for the executed gates.

This document describes the local, Docker-free two-agent match path. Two modes
share the same World, roster, observation and receipt rules:

- **Real-time** (`real_time: true`): the engine owns one clock; agents submit
  actions asynchronously and the game keeps advancing while either agent thinks.
- **Synchronous** (`real_time: false`): both agents submit a decision for the
  current tick, then `AdvanceMatch` applies both batches and advances one shared
  tick budget. This is the explicit `AdvanceMatch` baseline.

## What runs where

```text
Qwen-A (port 8000)  Qwen-B (port 8000)
        \                  /
             MatchRunner (Python)
     long-poll observations, submit actions, fetch receipts
                    │
          RLBridge gRPC (port 9999)
                    │
          MatchState clock (C#, 25 TPS)
             /                  \
       Multi0 bridge        Multi1 bridge
             \                  /
                one OpenRA World
```

- `RLMatchCoordinator.cs` owns the clock and ticks the World independently of
  any RPC. It publishes a per-player observation every `observation_interval`
  ticks.
- `SubmitMatchActions` validates and queues a player's commands. It never
  advances the World. The response means "validated/queued", not "executed".
- `GetMatchReceipts` returns execution receipts keyed by the original request
  ID and original command index. A command can be accepted at submission and
  later rejected when it is issued.
- `GetMatchObservation` long-polls until a newer snapshot exists. Terminal
  snapshots are idempotent: they can be fetched repeatedly at the same tick.
- `FastAdvance` and legacy streaming are rejected for real-time match sessions.
- `AbortMatch` marks a technical termination (for example `wall_timeout`)
  without inventing a competitive result.

## Local prerequisites

- Conda environment `openra` (Python 3.11) with the project dependencies.
- A built local OpenRA tree at `./OpenRA`
  (`cd OpenRA && PATH=$HOME/.dotnet:$PATH make`).
- A local OpenAI-compatible model server, e.g. vLLM on
  `http://127.0.0.1:8000/v1` serving `qwen3.6-35b-a3b`.
- No Docker and no remote game server.

## Run

```bash
# Pure LLM vs LLM (no strategy injection or automatic attacks).
./scripts/run_agent_vs_agent.sh --config examples/config-agent-vs-agent.yaml

# Pure LLM vs deterministic script.
./scripts/run_agent_vs_agent.sh \
  --config examples/config-agent-vs-agent-script.yaml --duration 120 --ticks 3000

# Guided/demo profile with recommended_next and attack_nudge.
./scripts/run_agent_vs_agent.sh \
  --config examples/config-agent-vs-agent-demo.yaml

# Script vs script, public spawns: deterministic referee/replay test.
./scripts/run_agent_vs_agent.sh \
  --config examples/config-agent-vs-agent-script-vs-script.yaml --ticks 3000

# Synchronous AdvanceMatch baseline.
./scripts/run_agent_vs_agent.sh \
  --config examples/config-agent-vs-agent-sync.yaml --ticks 500
```

Engine-only checks (no model required; the daemon must be running):

```bash
conda run -n openra python scripts/smoke_match_m6.py
conda run -n openra python scripts/smoke_match_surrender.py
conda run -n openra python scripts/smoke_match_fairness.py
conda run -n openra python scripts/smoke_match_lifecycle.py
conda run -n openra python scripts/smoke_match_sync.py
conda run -n openra python scripts/smoke_match_cloak.py
conda run -n openra python scripts/play_replay.py <run>/game.orarep \
  --expected-ticks 500
```

## Configuration

`examples/config-agent-vs-agent.yaml` is the pure LLM-vs-LLM config.

| Key | Meaning |
|---|---|
| `real_time` | `true` for the server clock; `false` for synchronous `AdvanceMatch` |
| `ticks_per_second` | Server clock rate; 25 is the normal OpenRA rate |
| `observation_interval` | Publish observations every N ticks |
| `advance_ticks` | Shared tick budget for each synchronous step |
| `max_ticks` | Truncate at this tick (0 = unlimited) |
| `max_wall_time_s` | Runner wall-clock budget; timeout aborts technically |
| `fair_observation` | Strip hidden enemy production/ammo/activity fields |
| `reveal_spawns` | Expose the opponent's actual home cell. Default `false`; deterministic script tests may enable it |
| `llm.profile` | `pure`, `guided`, or `demo` |
| `llm.attack_nudge` | Only allowed with `profile: demo`; appends attacks for a large idle army |
| `llm.enable_thinking` | Keep `false` for Qwen3 hybrid models; otherwise reasoning consumes the token budget |
| `script.attack` | Enable/disable attacks for a scripted player |
| `script.army_size` | Combat-unit threshold before a script attacks |
| `script.attack_interval_ticks` | Minimum ticks between script attacks |
| `script.target_units_first` | Prefer visible enemy units over buildings when attacking |
| `script.build_army` | Set `false` for an economy-only controlled defender |

### Policy profiles

| Profile | `recommended_next` | Strategy caps | Automatic attack |
|---|---|---|---|
| `pure` | no | no | no |
| `guided` | yes | no | no |
| `demo` | yes | yes (legacy) | only with `attack_nudge: true` |

Pure mode still removes malformed commands, duplicates, items not present in
`available_production`, placements that are not complete, and builds already in
the queue. It never chooses a strategy or blocks a legal strategic choice.
Every step records `policy.raw_commands`, `policy.sanitized_commands` and
`policy.injected_commands` so a run can be audited.

## Fairness and permissions

- Every command's subject actor must belong to the submitting player.
- Actor targets require shroud visibility **and** native
  `Actor.CanBeViewedByPlayer`, which also honors cloak/disguise visibility
  modifiers. Hidden actor IDs cannot be used as attack targets.
- With `fair_observation: true`, visible enemy buildings do not expose their
  production queue, power, rally point or sell value; enemy units do not expose
  ammo, stance, current activity or veterancy.
- The spatial enemy-density channels use the same native visibility check. The
  live cloak smoke (`scripts/smoke_match_cloak.py`) verifies that an undetected
  `thf` on a fully visible cell contributes zero unit density and is absent
  from both entity lists.
- Spatial resource density uses a per-player last-seen map: currently visible
  cells are refreshed, explored-but-fogged cells keep their last observed
  value, and never-seen cells stay zero.
- Actual opponent home cells are hidden by default. Own home cells remain
  visible in the player's own observation. `reveal_spawns: true` is opt-in for
  deterministic tests, not the fair default.

## Lifecycle and idempotency

- A real-time match requires exactly two distinct external `rl-agent` players.
  Requested `player_ids` must equal the actual external roster; invalid or
  partial selection fails before a running match is registered.
- Session creation is cancellable. `CreateSession` waits for initial
  observations, reports initialization errors, destroys failed sessions, and
  cleans up on cancellation. Local resources are rolled back until the ready
  handoff; a match is registered only after `Start()` succeeds.
- Request IDs are validated for the lifetime of the match (bounded at 20,000
  cached requests). An old ID is never silently re-executed; reuse with
  different payload returns `request_id_conflict`, and a full cache rejects new
  IDs with `request_cache_full`. Payload identity is a length-delimited SHA-256
  digest, including `expected_tick`, so delimiter-like strings cannot collide.
- Request shape (request ID length, command count, item length, request bytes)
  is checked before the shared lock; hashing and queue work happen only after
  admission. Requests are capped at 32 commands and 32 queued batches per
  player; real-time submissions use a token-bucket request rate.
  The clock applies at most two batches / 64 commands per player per tick and
  alternates which player drains first. Synchronous play accepts one distinct
  decision per player per tick; cached retries are read-only and the step cache
  is byte-bounded with identity tombstones.
- Match RPCs own explicit active-operation entries. Close rejects new work,
  `Stop` joins the clock and drains in-flight operations, and Abort publishes
  unavailable terminal snapshots without serializing game state. Destroy is
  serialized/idempotent; non-stopping matches are quarantined rather than
  disposed live.
- Terminal observations for both players are staged before publication. A
  serialization failure replaces both snapshots with explicit unavailable
  terminal observations and errors, never a stale payload beside a newer wrapper.

## Result semantics

| End reason | `technical_failure` | `winner` | Player `result` |
|---|---|---|---|
| `victory` / `elimination` | false | winner ID | `win` / `lose` |
| competitive `draw` | false | empty | `draw` |
| `tick_limit` | false | empty | empty |
| `wall_timeout` / `error` / `aborted` | true | empty | empty |

Technical exits are never reported as a win or draw. The runner refuses to
finalize without a confirmed terminal state, validates wrapper/inner tick,
done and result consistency, and fetches both terminal observations before
destroying the World. A technical exit can still have complete forensic
artifacts; `artifacts_complete` is separate from competitive result semantics.

## Artifacts

Artifacts are written under `~/.openra-rl/matches/<timestamp>-<id>/`:

```text
match.json                        # config, provenance, result, final summary
config.json                       # resolved runner configuration
events.jsonl                      # match/decision/timing/error events
players/Multi0.steps.jsonl        # one line per decision
players/Multi0.final.json         # terminal raw observation
players/Multi0.receipts.jsonl     # execution receipts
players/Multi1.*                  # same for the other player
game.orarep                       # match-scoped replay copy
```

`match.json` includes `seed` (resolved, even when the request used 0),
`receipt_count`, `receipt_rejected_commands`, `final_snapshot_tick`,
`engine_build` (version, launch assembly-path SHA-256, MVID, stability, map
hash/source), full git status lists, source/engine-source/rules manifests,
`snapshots_complete`, `receipts_complete`, `replay_present`,
`replay_structural`, `result_semantics_valid`, `checkpoint_count`,
`replay_state_equivalent` (sidecar verification) and `artifacts_complete`.
Unavailable terminal snapshots are explicit and are never summarized as zero
units/buildings.
Replay lookup requires the session ID in the filename; the runner never copies
an unrelated newest replay. The recorder writes the effective live frame
(including the bootstrap frame), not the pre-projection send frame.

Replay checks:

```bash
# Fast structural check.
python scripts/validate_replay.py path/to/game.orarep --expected-ticks 3000

# Native headless playback; exits when FinalGameTick is reached.
python scripts/play_replay.py path/to/game.orarep --expected-ticks 3000 \
  --checkpoints path/to/checkpoints.jsonl
python scripts/verify_replay.py path/to/run
```

## Current limitations

- M6 targets exactly two external players. Larger free-for-alls are not part
  of this milestone.
- Observations are published at a fixed interval; event-based interrupts
  (`enemy_spotted`, `under_attack`) are not wired into the real-time path yet.
- Pure Qwen behavior is model-dependent. The harness does not guarantee that a
  pure model builds an army or finishes a game.
- The demo profile's attack nudge is a demonstration/evaluation aid, not an
  engine rule.

## Local verification

Environment: local OpenRA build from this repository (headless Null renderer,
multi-session gRPC on 9999), conda env `openra`, local vLLM serving
`qwen3.6-35b-a3b` on `http://127.0.0.1:8000/v1`.

| Check | Result |
|---|---|
| Engine build (`cd OpenRA && make`) | Success, 0 warnings/errors |
| Python tests | 734 passed, 2 skipped |
| Engine tests (`TZ=UTC`) | 495 passed, 2 skipped |
| `scripts/smoke_match_m6.py` | Clock advances with no RPC; partial selection rejected; cross-owner deploy rejected; lifetime retry; conflict; receipts; rate limit |
| `scripts/smoke_match_fairness.py` | Hidden/revealed spawns; technical abort with empty results |
| `scripts/smoke_match_lifecycle.py` | Five cancelled creates followed by a clean recovery match |
| `scripts/smoke_match_sync.py` | Barrier rejection, step idempotency/conflict, terminal step, real-time isolation |
| `scripts/smoke_match_cloak.py` | Undetected cloaked `thf` absent from entity and tensor observations |
| Script vs script | Controlled same-map side-swaps (six runs, seeds 101/202/303) and simultaneous draw; all replay state-equivalent |
| Pure LLM vs script / pure vs pure / demo | Pure profile `injected=0`; actual outcomes recorded, no promised win |
| Replay | Structural validation + native playback + canonical state checkpoints; 18 final runs state-equivalent; altered-order/tamper cases fail closed |
| Synchronous baseline | 500-tick `AdvanceMatch` run with complete artifacts and native replay |

Historical artifacts from earlier prototypes are not relabeled; their
`final_summary` may reflect the last decision observation rather than the true
terminal tick. New runs set `artifacts_complete` explicitly.
