# JEPA / World-Model Data Pipeline

This directory contains a scripted data collector, a versioned on-disk format,
validation tools, and a small action-conditioned JEPA trainer. It learns latent
dynamics; it does **not** train a policy.

```
scripted policy
  └─ CollectionAdapter (one OpenRA session)
       └─ OpenRAEnvironment.collection_step()
            ├─ commands + requested ticks
            ├─ state_t, state_{t+1}
            └─ TrajectoryRecorder -> atomic v2 shards
                 └─ JEPATrajectoryDataset -> JEPA
```

## 1. Start the local daemon

The collector talks to the local OpenRA gRPC daemon (`:9999`). Start the local
server first (no Docker):

```bash
conda activate openra
./scripts/run_local_server.sh 8010
```

Check:

```bash
curl -s http://localhost:8010/health
```

## 2. Collect scripted trajectories

```bash
conda activate openra

python scripts/collect_jepa.py \
  --config examples/config-jepa-collection.yaml \
  --output ~/.openra-rl/datasets/jepa-openra \
  --workers 4 \
  --target-transitions 10000 \
  --min-episodes 20
```

Useful options:

```bash
--maps singles.oramap,ore-gardens.oramap,sudden-death.oramap
--policies balanced,infantry_rush,vehicle_push,defensive,exploration,legal_random
--opponents beginner,rush
--max-ticks 30000 --max-transitions 1200
--resume          # reuse tasks.jsonl and skip completed tasks
--dry-run         # print tasks without connecting
```

Targeted movement batch command (recommended before action experiments):

```bash
python scripts/collect_jepa.py \
  --config examples/config-jepa-collection.yaml \
  --output ~/.openra-rl/datasets/jepa-openra-v1 \
  --maps singles.oramap,ore-gardens.oramap,sudden-death.oramap \
  --opponents beginner,rush \
  --policies balanced,infantry_rush,vehicle_push,defensive,exploration \
  --workers 4 \
  --target-transitions 26000 --min-episodes 48 --max-episodes 48 \
  --max-ticks 22000 --max-transitions 550
```

Include `vehicle_push` explicitly; the previous 48-episode batch used only
infantry/economy policies and produced just 2 episodes with combat vehicles.
The validator's coverage line is the acceptance check for the next batch.

For the next 100-episode vehicle/combat batch, use the dedicated config:

```bash
python scripts/collect_jepa.py \
  --config examples/config-jepa-collection-vehicle.yaml \
  --output ~/.openra-rl/datasets/jepa-vehicle-v2-next
```

It weights `vehicle_push` at 40% and enforces the coverage gate described in
section 5. The existing formal batch at `jepa-vehicle-v2` is preserved; the
collector refuses to add episodes to it without `--resume`. Do not start
training until the validator reports the expected vehicle, war-factory and
terminal counts.

The terminal-focused batch that produced `jepa-vehicle-v3` uses
`examples/config-jepa-collection-vehicle-terminal.yaml`. It keeps both
`beginner` and `rush` but assigns explicit opponent weights (20%/80%) because
`beginner` games often hit the tick limit without a terminal. It writes to
`jepa-vehicle-v3` and uses a fresh seed. Do not reuse `jepa-vehicle-v2` without
`--resume`; the collector now refuses to add episodes to an existing dataset
otherwise.

The updated policy reduces attack-order spam and adds maneuver phases. On the
48-episode targeted batch, `move` alignment was 0.70 and `attack_move`
alignment 0.86 among actors that moved, versus a 0.04 movement rate for the old
attack-move-heavy batch. Use targeted data, not only the original 100k batch,
for action-conditioning experiments.

Two collection bugs were found and fixed after inspecting stalled episodes:

- building affordability used `cash` only, while the engine pays from
  `cash + ore`; seven of fifteen 313-step `vehicle_push` stalls already had
  enough combined funds for a war factory;
- any production queue blocked construction, including infantry/vehicle queues;
  only Building/Defense queues now block the next building;
- `build_order` is now executed as explicit cumulative stages rather than
  scanned against final counts. One power plant and one refinery therefore lead
  to the war factory instead of a second power plant.

Placement candidates also filter the serializer's passability channel for land
buildings. That channel describes movement for the first locomotor, not full
building legality, and water is impassable to land units. Naval buildings are
therefore excluded from that filter; the engine still validates requested cells
and auto-places if a candidate is rejected. Failed or superseded collection
attempts are moved to `_failed_episodes/` and never enter the episode index or
splits.

The collector writes to `output_dir`:

```
dataset_meta.json
tasks.jsonl
task_status.jsonl
episode_index.jsonl
splits/
  train.json
  val.json
  test.json
  split_meta.json
validation_report.json
<timestamp>-<episode_id>/
  meta.json
  shard_00000/
    spatial.npy        (N+1, 9, H, W) float16
    scalars.npy        (N+1, 22)      float32
    state_ticks.npy    (N+1,)         int64
    entities.jsonl     N+1 lines (units, buildings, visible enemies)
    transitions.jsonl  N lines (commands, requested/actual dt, source)
    rewards.npy        (N, 2)         [engine, shaped]
    reward_valid.npy   (N, 2)         bool
    reward_vector.jsonl
    terminated.npy     (N,)
    truncated.npy      (N,)
    checksums.json
    COMMITTED
```

Each transition owns both spatial endpoints; `N` transitions always correspond
to `N+1` states. Shards are written to `.partial` and atomically renamed after
checksums and `COMMITTED` are written. Readers ignore incomplete shards.

`actual_dt` is always the tick difference, never the requested advance size.
`requested_ticks` is kept separately.

### Policies

| Policy | Behaviour |
|---|---|
| `balanced` | economy + barracks + war factory, mixed army |
| `infantry_rush` | earlier barracks and larger infantry group |
| `vehicle_push` | refinery/war factory first, vehicle-heavy |
| `defensive` | more guards and defensive structures |
| `exploration` | sends a scout toward map centre |
| `legal_random` | mostly balanced, occasional random move |

Each episode stores `policy`, `policy_seed`, `game_seed`, map and opponent in
`meta.json`.

## 3. Validate and summarise

```bash
python scripts/validate_jepa_dataset.py --data ~/.openra-rl/datasets/jepa-openra
python scripts/summarize_jepa_dataset.py --data ~/.openra-rl/datasets/jepa-openra
```

Validation checks:

- v2 format and committed shards
- array/JSONL counts and shapes
- checksums
- `tick_before` / `tick_after` / `actual_dt` consistency
- strictly increasing ticks
- terminal/truncated transitions only at the shard end
- command coverage, policy/map/result distribution
- command effects: whether the acting unit actually moved and whether the
  displacement aligns with a move/attack-move target
- event coverage: episodes with combat vehicles / war factories, observed unit
  spawns, vehicle spawns, and HP-drop transitions
- train/val/test overlap and unassigned episodes

A report is written to `validation_report.json`. The collector runs validation
automatically unless `--no-validate` is passed. The vehicle collection config
sets `coverage_profile: vehicle-v2`, which fails the batch unless at least 100
episodes are present and it meets all four ratios: 20% vehicle episodes, 30%
war-factory episodes, one vehicle spawn per episode, and 30% natural terminals.
Run the same gate manually with:

```bash
python scripts/validate_jepa_dataset.py \
  --data ~/.openra-rl/datasets/jepa-vehicle-v2
```

`--coverage-profile` defaults to `auto`, which follows the profile recorded in
the dataset's `dataset_meta.json`. Re-running validation therefore cannot clear a
declared gate by accident. A stricter profile may be applied; downgrading it
requires `--allow-coverage-override`, and the resulting report is marked
diagnostic with `training_ready=false`. Missing or malformed `dataset_meta.json`
is an integrity error, not an implicit `none` profile. The report fingerprint
covers the manifests plus every file in every episode directory, so a changed
shard or a newly added episode makes the report stale even when the five
manifests are unchanged.

The trainer is fail-closed: a missing, unreadable, stale, pre-v2, overridden, or
failed report blocks training. `--allow-data-errors` is the only override and is
for diagnostics only. To train on a moved-but-identical dataset, re-run validation
so the report's manifest/content hashes match; the absolute path is not used as
an identity.

## 4. Train the JEPA

Training needs PyTorch. The `openrarl` conda env has it; `openra` does not.

```bash
conda activate openrarl

python scripts/train_jepa.py \
  --data ~/.openra-rl/datasets/jepa-targeted-v1 \
  --output runs/jepa-targeted \
  --seq-len 4 --batch-size 32 --epochs 8 \
  --image-size 96 --visibility-mode conservative \
  --target-mode online --aux-weight 1.0 --require-commands \
  --action-context-mode initial --open-loop-prob 0.25 \
  --normalization-seed 0
```

`--action-context-mode initial` is required for honest open-loop evaluation.
`--normalization-seed` is independent of `--seed`; keep it fixed across seeds
so raw MSEs share a scale.
`--open-loop-prob` controls how often the structured head is trained on its own
rollout. Optional experimental flags: `--direct-weight` (direct multi-horizon
head), `--delta-weight`, `--structured-noise`, `--aux-gate`,
`--gate-weight`, and `--no-aux-use-latent`.

`--visibility-mode raw` (default) trains on the serializer tensor as-is.
`conservative` masks resource density outside currently visible cells and
enemy density outside explored cells. Strict historical player-view memory is
not implemented.

`--require-commands` samples only sequences containing at least one command
transition. Use it to avoid a model that learns only the persistence baseline;
the diagnostics in `diagnostics.json` compare persistence, normal prediction,
and shuffled-action prediction.

The model:

- 9-channel CNN spatial encoder (`--width`, `--embed-dim`)
- scalar encoder for economy/military state
- entity encoder over own units, buildings, visible enemies and production
  queue rows (type, HP, position, activity, production progress)
- movement-sensitive derived features (unit centroid relative to base, spread,
  counts, production progress)
- action encoder over command sets: action one-hot, actor/target hashes,
  actor/target types, actor HP/position, target position and relative offset,
  item hash, `requested_ticks`, and command count
- residual predictor `(z_t, a_t) -> z_{t+1}`
- structured auxiliary head `(z_t, a_t, state_t) -> delta state`; an optional
  per-feature gate (`--aux-gate`) lets unpredictable features stay at
  persistence
- optional direct multi-horizon head `(z_t, a_t, state_0) -> state_0 + delta_h`
  (`--direct-weight`)
- EMA or stop-gradient target encoder (`--target-mode ema|online`)
- VICReg regularisation on encoder states (not on predictor outputs)

Structured targets concatenate the 22 normalized scalars and 39 normalized
derived features. Normalization is fitted on the training split used for
dynamics and stored in the checkpoint, so train/val/test use identical
statistics. When `--require-commands` is set, that fitting set is the
command-containing subset; this is consistent across seeds but is a known
coverage limitation for late-game states with no commands.

Action features have three grounding modes:

| Mode | Meaning | Valid for |
|---|---|---|
| `teacher` | actor/target context from the true state at every step | one-step conditional prediction only |
| `initial` | all commands grounded in the initial state | open-loop rollout |
| `none` | command-intrinsic fields only | open-loop rollout |

Do not use `teacher` grounding to claim multi-step open-loop performance: it
leaks future observations through the action features.

For inference and planning, use `JEPA.open_loop_rollout(initial_observation,
commands, dt)`. It receives only the initial observation and the supplied
command sequence; it never accepts future observations. `forward(open_loop=True)`
is the training/evaluation path and requires the full sequence to compute
targets, but its predictions use the same recurrence as the rollout API.

Outputs:

- `last.pt`, `best.pt`
- `metrics.jsonl`
- `run_meta.json` — command, exact args, git state, split/source hashes and
  normalization hashes
- `source_snapshot/` — copies of `model.py`, `dataset.py`, `train.py`,
  `recording.py`, `reporting.py` and `collection/validation.py`, plus a hash
  manifest, so a run can be audited even after the working tree changes
- `probe.json` — ridge probe fitted on **train** and evaluated on **val/test**
- `diagnostics.json` — same-horizon persistence, no-action, shuffled-action,
  teacher-forced structured, open-loop structured and direct multi-horizon
  MSE, including per-horizon values

The trainer refuses to reuse a directory that already contains a run unless
`--overwrite` is passed. Data validation runs before any output mutation; an
overwrite moves the previous `metrics.jsonl` to
`metrics.overwrite-<timestamp>.jsonl` rather than deleting it. This prevents
both appending a second run to existing metrics and losing history when a
restart is rejected.

The probe is fitted on separate probe datasets that do **not** apply the
`--require-commands` filter, and samples are stratified into early/mid/late
thirds of each episode. This avoids fitting almost entirely on the opening
seconds of each game. Scalar and derived normalization is shared by
train/val/test. Earlier results that standardized train and validation but not
test, or that sampled probes only from the first few episodes, are not
comparable.

### Action-conditioning check

Train two models with identical data, seed and budget:

```bash
# action-conditioned
python scripts/train_jepa.py --data DATA --output runs/action \
  --epochs 8 --aux-weight 1.0 --target-mode online --require-commands \
  --action-context-mode initial --open-loop-prob 0.25 \
  --normalization-seed 0

# zero-action control (identical except for the action ablation)
python scripts/train_jepa.py --data DATA --output runs/noaction \
  --epochs 8 --aux-weight 1.0 --target-mode online --require-commands \
  --action-context-mode initial --open-loop-prob 0.25 \
  --normalization-seed 0 --zero-actions
```

Compare them on held-out episodes:

```bash
python scripts/eval_jepa_ab.py \
  --action-run runs/action --noaction-run runs/noaction \
  --data DATA --splits val,test --require-commands --per-episode
```

The evaluator writes a `protocol` block with the action context mode,
normalization hashes, split/data fingerprints, source hashes and shuffle seed.
It refuses checkpoint pairs with different normalization or split manifests, and
refuses teacher-grounded open-loop results unless `--allow-invalid-open-loop` is
passed. Open-loop is also reported against initial-state persistence, not only
step-wise persistence. Cross-model raw latent MSE gains are not emitted; only
within-model persistence ratios are meaningful.

Two controls are reported separately:

- **independent no-action**: a separately trained zero-action model; this is
  the A/B comparison;
- **same-model zero**: the action model itself with its commands zeroed; this
  measures action dependence and is not an independent model.

Target-group gains are computed from the independent no-action model. The
same-model ablation is printed alongside but must not be labelled an A/B gain.
When checkpoints record different source hashes, the evaluator warns that the
pair is not a frozen-code A/B. The summarizer requires both action and
no-action source inventories, a complete required file set, and identical
hashes across all runs before reporting `source_frozen=true`; missing or partial
inventories are not treated as frozen. The baseline comparator additionally
requires matching data fingerprints, action grounding, visibility, frame stride
and command thresholds, not only sequence length and image size.

To test the direct multi-horizon objective, add `--direct-weight 1.0` to both
runs. This is a separate experiment; keep the no-direct pair as the baseline.

For final claims, repeat the pair with at least three seeds and aggregate:

```bash
python scripts/summarize_jepa_ab.py \
  --eval runs/eval-s7.json runs/eval-s17.json runs/eval-s27.json
```

Report the mean and spread of the within-model persistence ratios and the
action-vs-no-action gains. Do not select a seed after seeing its result. Keep
`--normalization-seed` fixed across the seeds; only `--seed` should change. The
summarizer reports sample standard deviations and Student-t 95% intervals for
the seed-level values; these are descriptive. For per-episode metrics it reports
a two-way bootstrap (`bootstrap_95_low`/`bootstrap_95_high`) that resamples both
evaluated episodes and trained seeds, then averages all selected episode/seed
cells. This retains shared seed effects instead of averaging them away. It also
reports the episode-equal mean alongside `sample_weighted_mean`; they answer
different questions and must not be conflated. Resampling does not create new
games or turn three trained seeds into a large sample, so the interval remains a
development-set uncertainty statement.

Protocol invariants for every new comparison:

- open-loop uses `initial` or `none` action grounding; `teacher` is rejected;
- all seeds share the same `--normalization-seed` and split manifest;
- metrics are sample-weighted, including per-horizon curves;
- the no-action control receives zero actions in every branch, including the
  shuffled diagnostic;
- each run uses a new directory and writes `run_meta.json`; the evaluator
  refuses checkpoint pairs whose normalization or protocol differ;
- `bench_upload` stays false.

Reference protocol: 48 targeted episodes / 23,829 transitions, three training
seeds (7, 17, 27), `--action-context-mode initial`, `--open-loop-prob 0.25`,
`seq_len=4`, image size 96, 2,500 optimizer steps. Current artifacts:

- `~/.openra-rl/runs/ab6-s{7,17,27}-eval-v3.json`, `ab6-multiseed-v5.json`
- `~/.openra-rl/runs/ab13-direct-s{7,17,27}-eval-v4.json`,
  `ab13-direct-multiseed-v6.json`
- `~/.openra-rl/runs/ab13-ridge-v4.json`, `ab13-direct-comparison-v6.json`
  (matched ridge protocol; MLP not rerun)
- `~/.openra-rl/runs/ab13-ridge-v3.json`, `ab13-mlp-v3.json`,
  `ab13-direct-comparison-v4.json` (legacy baseline protocol; diagnostic only)
- `~/.openra-rl/runs/ab13-direct-comparison-v5-diagnostic.json` (explicitly
  mixed baseline protocol; never cite as a matched comparison)
- `~/.openra-rl/runs/v3-direct-s{7,17,27}-eval.json`,
  `v3-direct-multiseed.json`
- `~/.openra-rl/runs/v3-ridge.json`, `v3-mlp.json`, `v3-mlp-s1.json`,
  `v3-mlp-s2.json`, `v3-mlp-multiseed.json`, `v3-direct-comparison.json`
  (comparison table uses MLP seed 0; the three-seed MLP range is in the v3
  results text)

Older `*-eval.json` and `*-eval-groups.json` reports are preserved but their
target-group fields mixed the same-model zero ablation with the independent
A/B control. Do not reuse those target-group numbers; use the `-v3`/`-v4`
evaluation reports. The `-v5` (autoregressive) and `-v6` (direct) summaries use
the corrected two-way bootstrap. The earlier `-v4` summaries sampled a seed
independently per episode and must not be cited as corrected crossed intervals.
Cross-model latent gain fields in older summaries are not evidence and are no
longer produced. The old ridge/MLP reports predate the required action-context,
visibility, stride and command-threshold fields; the comparator rejects them
unless `--allow-baseline-mismatch` is passed for a clearly diagnostic table.
The ab13 ridge was rerun as `ab13-ridge-v4.json`; its MLP remains legacy and
diagnostic. For v3, both `v3-ridge.json` and a one-seed `v3-mlp.json` were rerun
with the current protocol and compare cleanly.

The test split has been inspected across several iterations. Treat it as a
development reference, not a final blind test; collect a fresh holdout before
making a final generalization claim.

The three **autoregressive** seeds used different normalization samples,
because `--normalization-seed` was added after they finished. Raw MSEs are
therefore **not averaged across seeds**: each action/no-action pair shares
normalization, so persistence ratios and action-vs-no-action gains remain
comparable. The direct three-seed set used a fixed `--normalization-seed 0`, so
its raw MSEs are comparable across seeds. Future runs should keep the same
normalization seed across training seeds.

| Split | Latent action / persistence | Latent no-action / persistence |
|---|---:|---:|
| val | 0.772 ± 0.038 | 0.925 ± 0.033 |
| test | 0.700 ± 0.060 | 0.935 ± 0.032 |

Latent MSEs are not comparable across differently initialized models; the
within-model persistence ratio is the useful comparison. Cross-model raw latent
MSE "gains" are not reported: each model learns its own latent scale, and a
smaller number does not establish better action-conditioned dynamics.

Structured prediction uses standardized scalars plus derived features:

| Split | Teacher action / persistence | Open-loop action / persistence | Open-loop gain vs initial | Open-loop action gain |
|---|---:|---:|---:|---:|
| val | 0.842 ± 0.000 | 1.421 ± 0.004 | +28.03% ± 0.19% | +3.80% ± 0.03% |
| test | 0.909 ± 0.005 | 1.996 ± 0.040 | +13.20% ± 1.75% | +1.36% ± 1.36% |

The ± values are seed standard deviations. Student-t 95% intervals for the
seed-level action gain are `[+3.73%, +3.86%]` on val and
`[-2.01%, +4.72%]` on test: val is consistent across seeds, test is not
estimated precisely enough to claim a stable positive effect.

Per-episode open-loop action gain is +5.0% ± 3.7% on val (5/5 episodes) and
+7.2% ± 8.2% on test (4/5). Open-loop rollout beats holding the initial state
fixed in all three seeds, but the action effect is small and not uniform across
test episodes. Step-wise persistence (copying the true previous state) remains
a stronger information baseline beyond horizon 1. Do not present the open-loop
result as evidence of multi-step planning.

The three-seed target-group decomposition uses the **independent** no-action
model. The last column is the same-model zero ablation, shown separately:

| Group | val A/B gain | test A/B gain | test action / initial | test same-model zero |
|---|---:|---:|---:|---:|
| production | +6.85% ± 1.40% | +11.29% ± 1.81% | 0.594 | +31.19% ± 3.58% |
| own buildings | +7.71% ± 2.63% | +7.63% ± 3.40% | 0.265 | +30.34% ± 2.64% |
| unit types | +9.55% ± 2.50% | +7.37% ± 1.54% | 0.778 | +24.71% ± 1.93% |
| own units | +3.77% ± 0.88% | +4.28% ± 1.11% | 0.633 | +6.73% ± 0.45% |
| scalars | +4.92% ± 0.73% | +0.65% ± 1.27% | 0.995 | +3.40% ± 0.54% |
| combat | +0.81% ± 0.15% | -0.38% ± 0.63% | 0.945 | +0.78% ± 0.48% |
| enemy units | +0.60% ± 0.32% | -0.69% ± 0.25% | 0.914 | -0.16% ± 0.27% |
| enemy buildings | +5.03% ± 1.22% | -1.81% ± 2.67% | 1.214 | -1.39% ± 1.16% |

Production, own buildings and unit types improve consistently, but the
independent A/B gains are 7–11%, not the 25–31% previously reported from the
same-model ablation. Combat and enemy state remain weak; enemy buildings are
worse than initial-state persistence on test. The same-model zero gain is much
larger than the independent A/B gain, which is exactly why the two controls
must not be conflated.

The direct multi-horizon head has three seeds with the same
`--normalization-seed 0` protocol:

| Split | Direct / initial | Direct action gain | Open-loop action gain | Per-episode direct gain |
|---|---:|---:|---:|---:|
| val | 0.727 ± 0.003 | +4.28% ± 0.39% (3/3) | +4.75% ± 0.06% | +4.52% ± 2.05% (5/5) |
| test | 0.853 ± 0.008 | +0.63% ± 0.97% (2/3) | +2.48% ± 0.95% | +4.42% ± 5.21% (4/5) |

The direct head beats initial-state persistence, but it is **not** consistently
better than the autoregressive open-loop head. On test the two heads have
almost identical overall MSE (0.1016 each). Direct has lower MSE at h3/h4 but
higher MSE at h1/h2; do not describe it as uniformly better. Direct test action
gain is small, seed 27 is negative, and its t interval includes zero; at h4 its
action gain is -0.10%, while the autoregressive head is +1.52%. Do not claim
direct superiority or planning readiness from these results.

Per-horizon comparison (test, action gain, ab13 checkpoints):

| Head | h1 | h2 | h3 | h4 |
|---|---:|---:|---:|---:|
| direct | +1.42% | +1.44% | +0.49% | -0.10% |
| autoregressive open-loop | +3.98% | +3.41% | +2.39% | +1.52% |

The seed-7 direct pair was trained with one source hash and its no-action
control with another because the rollout API was added between them. The
evaluator reports this as source drift. The checkpoints and metrics are
preserved, but a final claim should rerun the pair under one frozen commit.

Independent baselines use the same targets, normalization and split manifests.
Ridge and MLP receive the **initial** structured state plus the full command
sequence; they do not receive true intermediate observations. The JEPA
open-loop also starts from the initial observation, so this is a fair
structured-state comparison, while the baselines still see the exact initial
vector rather than an encoded image. Their training view is selected by a
deterministic episode/phase round-robin, truncated exactly to `--max-train`
rather than a chronological prefix, and recorded by index digest. Reports carry
the complete episode-content fingerprint plus baseline/evaluator source and
environment snapshots; the comparator rejects a different training view or
missing provenance. These are still not equal-compute or architecture-only
comparisons. The `dt`-matched comparison
(`state+dt` versus `state+action+dt`) is the correct linear/MLP action test;
adding `dt` only to the action model inflates the apparent action gain. An
older table that compared a `state`-only control with a `state+action+dt`
model mixed timing with action information.

| Split | h1 ridge dt-matched | h4 ridge dt-matched | h1 MLP dt-matched | h4 MLP dt-matched |
|---|---:|---:|---:|---:|
| val | +2.4% | +12.3% | +9.5% | +20.2% |
| test | +0.9% | +3.5% | +15.9% | +22.5% |

At h4 on val the MLP (`state+action+dt`, 0.0702) beats both JEPA heads
(0.1036 open-loop, 0.1084 direct). On test both JEPA heads (0.1515 open-loop,
0.1431 direct) beat the MLP (0.1643). This is a mixed external check: the
learned model is not yet uniformly better than simple baselines. The MLP uses
validation early stopping; the test split is reported once and is still a
development reference, not a final blind test.

Per-horizon action gains expose a more important pattern. The JEPA's open-loop
action gain **decreases** with horizon, while ridge and MLP action gains grow:

| Split | h1 JEPA gain | h4 JEPA gain | h4 ridge dt gain | h4 MLP dt gain |
|---|---:|---:|---:|---:|
| val | +5.6% | +3.4% | +12.3% | +20.2% |
| test | +4.0% | +1.5% | +3.5% | +22.5% |

The ridge column is from the protocol-matched `ab13-ridge-v4.json` rerun. The
MLP column in this **ab13** table is legacy and diagnostic: that MLP was not
rerun, and its old report lacks the required protocol fields. Do not cite the
ab13 MLP comparison as matched evidence. The v3 section above has a separate,
protocol-matched three-seed MLP. The JEPA predicts action-independent state
evolution reasonably well but does not capture longer-horizon action effects as
well as the baselines. Improving this is more valuable than adding another
architecture variant.

Run the independent baselines with the **same** sequence/image/normalization
protocol as the JEPA checkpoint. `compare_jepa_baselines.py` refuses a mixed
table unless `--allow-baseline-mismatch` is passed:

```bash
python scripts/eval_jepa_baseline.py \
  --data ~/.openra-rl/datasets/jepa-targeted-v1 \
  --run ~/.openra-rl/runs/jepa-ab13-direct-action-s7 \
  --splits train,val,test --seq-len 4 --image-size 96 \
  --require-commands --max-train 20000

python scripts/eval_jepa_mlp.py \
  --data ~/.openra-rl/datasets/jepa-targeted-v1 \
  --run ~/.openra-rl/runs/jepa-ab13-direct-action-s7 \
  --splits train,val,test --seq-len 4 --image-size 96 \
  --require-commands --max-train 20000

python scripts/compare_jepa_baselines.py \
  --jepa-eval runs/ab13-direct-s7-eval-v4.json \
              runs/ab13-direct-s17-eval-v4.json \
              runs/ab13-direct-s27-eval-v4.json \
  --ridge runs/ab13-ridge-v4.json \
  --mlp runs/mlp-s0.json runs/mlp-s1.json runs/mlp-s2.json
```

The comparator averages every supplied MLP report by horizon and reports the
seed spread. It refuses a report with a missing complete-content digest,
training-view digest, baseline source inventory or matching protocol. For a
standalone baseline summary with per-episode crossed inference, use
`scripts/summarize_jepa_baselines.py`.

If there are fewer than 3 independent episode groups, the split manifest marks
`insufficient_for_heldout: true` and all episodes go to train. Do not report
those numbers as held-out performance.

## 5. Data volume

Native spatial storage is roughly:

```text
112 × 54 × 9 × 2 bytes  ≈ 109 KB / frame
128 × 128 × 9 × 2 bytes ≈ 295 KB / frame
```

Recorded batches:

- original mixed batch: 125 episodes, 102,464 transitions, 3 maps, ~20 GiB;
- targeted movement batch: 48 episodes, 23,829 transitions, 4.49 GiB;
- vehicle pilot: 100 episodes, 61,926 transitions, 11.67 GiB;
- vehicle v2 batch: 100 episodes, 103,850 transitions, 19.21 GiB;
- vehicle v3 batch: 100 episodes, 104,794 transitions, 21 GiB, all coverage
  gates passed.

The 48-episode targeted batch is narrow: only 2/48 episodes contain a combat
vehicle, 4/48 contain a war factory, and there are 1,143 observed unit spawns
(9 vehicles) and 3,539 transitions with an HP drop. It is still the dataset used
for the A/B results above because it was collected before the vehicle fixes.

The original batch is dominated by repeated attack orders and is not sufficient
for action-effect learning. The targeted batch has verifiable movement effects
and is the intended starting point for A/B action experiments. For useful
dynamics learning, aim for 10^5–10^6 validated transitions with multiple maps,
policies, opponents, and some terminal games.

### Vehicle v2 batch (failed gate)

The formal vehicle batch is `~/.openra-rl/datasets/jepa-vehicle-v2` (seed
20261205, 40,000 ticks / 1,600 transitions per episode, 80/10/10 split). It has
zero integrity errors/warnings and covers:

| Check | Result | Gate |
|---|---:|---:|
| Episodes with a combat vehicle | 44/100 | ≥20/100 |
| Episodes with a war factory | 78/100 | ≥30/100 |
| Vehicle spawns | 500 | ≥100 |
| Natural terminals | 28/100 | ≥30/100 |
| Transitions | 103,850 | — |
| HP-drop transitions | 22,988 | — |

The batch **fails the coverage gate by two terminal episodes**. Its
`validation_report.json` therefore contains one coverage error even though
integrity validation is clean. Do not weaken the threshold or silently use this
as training-ready data; either collect a terminal-focused supplement or run a
new 100-episode batch with a higher proportion of `rush` opponents. Adding 20
episodes is not automatically enough: at 120 episodes the 30% gate requires 36
natural terminals, so the supplement must contribute at least 8, and the same
gate must be declared before collecting.

### Vehicle v3 batch (training-ready)

The terminal-focused `jepa-vehicle-v3` batch is the first formal batch to pass
every gate. It used the terminal config with 85 `rush` / 15 `beginner` tasks
(weighted sampling), a fresh seed (`20261211`), and the full
40,000-tick / 1,600-transition limits:

| Check | Result | Gate |
|---|---:|---:|
| Episodes | 100 | 100 |
| Vehicle episodes | 54/100 | ≥20/100 |
| War-factory episodes | 85/100 | ≥30/100 |
| Vehicle spawns | 488 | ≥100 |
| Natural terminal episodes | 50/100 | ≥30/100 |
| Transitions | 104,794 | — |
| Split groups | 80 train / 10 val / 10 test | — |

The validation report has zero integrity and coverage errors and
`training_ready=true`. The 50 terminals are 47 losses and 3 wins; do not filter
the losses. Two failed/superseded attempts are quarantined under
`_failed_episodes` and excluded. This is the dataset to use for the next matched
training/evaluation run; do not mix it with the failed v2 batch. The 10-episode
test split has now been inspected and is small, so reserve a separate untouched
holdout before a final generalization claim.

The v3 training runs use `jepa-v3-direct-{action,noaction}-s{7,17,27}`, the same
direct-head hyperparameters as ab13, and a fixed `--normalization-seed 0`. Each
run writes `source_snapshot/` and a full action/no-action source inventory. All
six runs record identical non-empty hashes for the six required source files and
the three split manifests. Their saved source copies also match the recorded
hashes. This establishes agreement of those recorded files, unlike the
historical seed-7 drift case; it does not establish an immutable execution
environment or freeze the evaluator, dependencies, or engine. Do not select a
seed from test results; evaluate all three and aggregate with the current
summarizer.

#### v3 frozen-source results

All three pairs completed the configured 2,500-step budget, approximately 1.75
passes over the training sequences, not eight complete epochs or demonstrated
convergence. The evaluation reports pass the
open-loop protocol checks, and the summarizer reports `source_frozen=true` with
no required source missing and no source drift.

| Split | Open-loop A/B | Direct A/B | Open-loop vs initial | Direct vs initial |
|---|---:|---:|---:|---:|
| val | +6.12% ± 1.11% (3/3) | +2.04% ± 0.85% (3/3) | +27.71% ± 0.79% | +25.31% ± 0.32% |
| test | +6.17% ± 0.97% (3/3) | +2.49% ± 0.78% (3/3) | +26.79% ± 0.90% | +23.58% ± 0.47% |

On test, the per-episode open-loop gain is +8.63% with **10/10 positive
episodes** and a two-way bootstrap interval of [+6.04%, +12.06%]. The direct
per-episode gain is +2.63%, 9/10 positive, interval [+0.87%, +4.59%]. These
positive counts use each episode's mean across seeds, not 30 independent games.
The direct val **seed-level Student-t** interval includes zero
([-0.0645%, +4.1396%]); its **episode-equal crossed-bootstrap** interval does not
([+0.4168%, +3.9337%]). The test seed-level open-loop mean (+6.17%), episode-equal
mean (+8.63%), and sample-weighted mean of episode gains (+8.99%) are different
estimands, not interchangeable error bars on one number. This is a positive
predictive association across the three runs and ten test episodes, not proof
of causal action effects, new-environment reproducibility, or planning value.

The horizon pattern is still the main limitation. Test action gains:

| Head | h1 | h2 | h3 | h4 |
|---|---:|---:|---:|---:|
| JEPA open-loop | +5.24% | +7.16% | +6.33% | +5.78% |
| JEPA direct | +3.60% | +5.62% | +1.62% | +0.68% |
| Ridge dt-matched | +2.85% | +10.22% | +12.83% | +12.93% |
| MLP dt-matched (3 seeds) | +4.09% | +13.02% | +14.78% | +15.94% |

JEPA's action gain is roughly flat and is competitive with ridge/MLP near h1;
the baselines gain much more at h2–h4. The MLP test h4 seed-level gain is
+15.94% ±1.01%, but its episode-equal mean is +8.41% and the crossed
episode/seed bootstrap is [-0.86%, +16.63%]. Val h4 is +12.80% ±0.61%
seed-level. The direct head is worse than the open-loop head at h3/h4 and
reaches -0.45% at val h4. Target-group gains are concentrated in production
(+15.6% test), with own units +3.5%, own buildings +2.4%, enemy units +2.4%,
enemy buildings +1.3%, and combat approximately zero. The clearest predictive
signal is in production; these observations do not establish causal production
effects, combat dynamics, or long-horizon planning. Horizons h1-h4 count
recorded transitions with variable observed dt, not a fixed number of seconds or
a strategic planning horizon.

The baseline dataset view and normalization match JEPA on val/test, including
all episode IDs and per-episode sample counts. The corrected baseline collector
selects exactly 20,000 training windows over all 80 training episodes by a
deterministic episode/phase round-robin; the selected index digest matches
across ridge and all MLP seeds. JEPA's training dataset has 45,732 windows from
80 episodes. Optimizer budgets, model inputs and checkpoint selection still
differ. Thus "protocol-matched" means matched evaluation data, normalization,
content fingerprint and training-view selection, not a controlled
architecture-only or equal-compute comparison. Absolute test h4 structured MSE
favors the baselines: JEPA open-loop 0.04306, JEPA direct 0.04674, ridge 0.03842,
and three-seed MLP 0.02830. The same ordering holds on val h4 (JEPA 0.04603,
ridge 0.04078, MLP 0.02716).

A development-budget experiment extended the same direct configuration from
2,500 to 10,000 steps across seeds 7/17/27, validation only. Absolute open-loop
MSE improved at h1-h4 for both action and no-action models in every seed. At h4,
action error fell 13.47% ± 1.12% and no-action 8.03% ± 1.56%; the A/B gain rose
from +5.86 to +11.43 percentage points. The h1 A/B ratio fell from +4.91 to
+3.99 pp because no-action improved slightly more, but both absolute errors
improved. Overall per-episode structured gain rose +5.27 pp (10/10 episode means
positive; descriptive bootstrap [+2.67, +7.59] pp). The 10,000-step budget was
therefore promoted. This changes the effective warmup as well as the number of
steps, and remains development-validation evidence rather than a final estimate.

A separate seed-7 no-latent ablation removed latent input from the structured
aux head only, at the same 10,000 steps. It did **not** improve structured
prediction: h4 open-loop action error rose 3.27% and no-action 1.44%, and the
A/B gain fell 1.60 pp. Overall per-episode open-loop gain changed -0.90 pp
(2/10 positive), with per-episode absolute error worse for both models. The
direct head was mixed and flat at h4. This does not support a latent-bottleneck
hypothesis and is not promoted to other seeds. The comparison verifies equal
actual steps and that only `aux_use_latent` changed.

See `jepa-v3-audit.md` for the completion review, remaining reporting gaps and
the recommended next experiment sequence.

The 20-fixed-task before/after check (same seed and task seeds) showed the
collection fixes working: vehicle episodes 2→7, war-factory episodes 6→16, and
313-step stalls 5→2. Natural terminals were 1/20 with the short budget and 6/20
with 40,000 ticks / 1,600 transitions. The preserved fixed-task batch is
`~/.openra-rl/datasets/jepa-vehicle-v2-fixed20`; its metadata references the
original `/tmp` output path, so pass `--data` explicitly.

A second 20-task run used the **same task records and the same
24,000-tick / 1,000-transition caps** as the short fixed20 batch. It executed
explicit cumulative build stages instead of scanning final desired counts:

| Metric | Short fixed20 | Staged20 | Long fixed20 |
|---|---:|---:|---:|
| Actual task caps | 24,000 / 1,000 | 24,000 / 1,000 | 40,000 / 1,600 |
| War-factory episodes | 16/20 | **18/20** | 11/20 |
| Vehicle episodes | 7/20 | **8/20** | 4/20 |
| Natural terminals | 1/20 | 5/20 | 6/20 |
| Transitions | 14,678 | 14,015 | 19,980 |

The short-vs-staged comparison is the only matched task/budget comparison: the
manifests are identical including caps, and player/enemy factions match. It is
an integrated policy improvement, not a single-variable ablation, because other
scheduler changes were also present in the working tree. The earlier
40,000/1,600 batch is a separate long-budget reference, **not** the "before" row
for staged20; it is preserved at
`~/.openra-rl/datasets/jepa-vehicle-v2-fixed20-long`.

Staged20 was launched with long CLI limits but reused the short task records
through `--resume`; `dataset_meta.json` therefore records long limits while the
authoritative `tasks.jsonl` still contains 24,000/1,000. Always inspect
`tasks.jsonl` when comparing collection batches. The preserved diagnostic batch
is `~/.openra-rl/datasets/jepa-vehicle-v2-staged20`; it declares the vehicle gate
and is therefore not training-ready at 20 episodes.

A 20-episode terminal-focused pilot used the same 40,000-tick / 1,600-transition
budget with explicit opponent weights (`rush` 80%, `beginner` 20%). It produced
10/20 natural terminals (all losses), 12/20 vehicle episodes, 17/20 war-factory
episodes, 130 vehicle spawns and 21,396 transitions. This clears the 30%
terminal rate with margin in a small sample and supports using the weighted
config for the next formal batch. The artifact is
`~/.openra-rl/datasets/jepa-vehicle-terminal-pilot20`; it is not training-ready
by itself because it has only 20 episodes. Do not treat the 50% pilot rate as a
guarantee for the 100-episode batch.

The terminal rate is driven by opponent: `beginner` rarely finishes, while
`rush` often does. Keep at least two opponents but weight `rush` higher for the
next terminal-focused batch.

The earlier pilot `~/.openra-rl/datasets/jepa-vehicle-v2-pilot100` is preserved
as auxiliary data (14/100 vehicle episodes, 25/100 war factories). Its metadata
still references the original `/tmp` path, so always pass `--data` explicitly.
It is not the formal batch.

## 6. What is missing / next

- The old 100-episode vehicle v2 batch has zero integrity errors but fails only
  on natural terminals (28/100 vs 30/100). It is preserved as a failed
  diagnostic batch. The new `jepa-vehicle-v3` batch passes every gate
  (`training_ready=true`, 50/100 terminals) and is the current training set. Its
  10-episode test split has now been inspected and is too small to serve as the
  only final holdout.
- Disk cleanup freed about 26 GiB of exploratory/temporary data; the formal v3
  batch occupies about 21 GiB. The direct-head three-seed action/no-action
  training and evaluation completed with fixed normalization and frozen source.
  The v3 results are a stable positive action signal but are not uniformly better
  than the simple baselines.
- `bench_upload` stays false; no local games or results were uploaded.
- True engine snapshot/restore is not implemented, so collection cannot branch
  from the same state for counterfactual actions.
- Teacher-forced structured prediction beats step-wise persistence. Open-loop
  rollout beats initial-state persistence and shows a small positive action
  effect, but it is still worse than step-wise persistence beyond the first
  step. On v3 the open-loop A/B gain is +6.2% on both val and test, but the gain
  is flat across horizons and ridge/MLP gain much more at h2–h4. The direct head
  is weaker at h3/h4 and reaches -0.45% at val h4.
- Three-seed A/B is available for both heads on targeted-v1 (seeds 7/17/27) and
  for the direct head on v3 with frozen source. The direct set shares
  `--normalization-seed 0`; the autoregressive targeted set predates that flag.
  Neither head is ready for planning claims.
- Raw MSEs from the autoregressive seeds are not comparable because
  normalization sampling differed. Use within-pair ratios and action gains for
  those runs; the direct seeds are directly comparable.
- Cross-model latent MSE gains are no longer reported. Compare each model to its
  own persistence baseline, not raw latent numbers across models.
- Per-episode intervals in `-v5` (autoregressive) and `-v6` (direct) use a
  two-way episode/seed bootstrap and are labelled descriptive; `-v4` intervals
  are superseded. They still come from the development split, not a fresh
  holdout.
- Historical checkpoints do not contain the complete action/no-action source
  inventory now required for `source_frozen=true`; the `-v5`/`-v6` summaries
  therefore report `source_frozen=false`. New runs record `source_snapshot/`
  and hashes for both members. The seed-7 direct pair still has source drift in
  `model.py`; preserve its results as diagnostic, but rerun the pair under one
  frozen commit before a final claim.
- The test split has been inspected across iterations. A fresh final holdout is
  predeclared in `jepa-holdout-protocol-v1.md`; it has not been collected or
  opened. Keep it untouched until model and analysis choices are frozen.
- The predeclared budget diagnosis in `jepa-budget-experiment-v1.md` found that
  10,000 steps improves absolute open-loop val error at every horizon for both
  action and no-action models in all three seeds, and raises the h2-h4 A/B gain.
  The h1 A/B ratio falls while both absolute errors improve. This is
  development-validation evidence, not a final holdout result.
- The seed-7 no-latent ablation in `jepa-single-factor-latent-v1.md` did not
  improve the structured auxiliary head; h4 open-loop error and A/B gain were
  worse. Do not promote it to other seeds or treat it as evidence that latent
  learning is useless. The next predeclared single-factor candidate is
  direct-head loss interference, not another automatic run.
- The old ab13 ridge/MLP reports predate the stricter baseline protocol and
  remain diagnostic. The v3 ridge and three-seed MLP are protocol-matched; both
  gain more than JEPA at h2–h4 (test h4: ridge +12.93%, MLP +15.94% ±1.01%,
  JEPA open-loop +5.78%). JEPA is competitive near h1, but the MLP is stronger
  even at test h1. The learned model is not uniformly better than simple
  baselines, so planning work would be premature.
- Probe train and validation/test phases are sampled from early/mid/late
  thirds of each episode, but held-out R2 for economy/military targets is still
  often negative. Do not interpret those probes as evidence of a general
  economic world model yet.
- The policy is a data generator, not a strong opponent. The formal batch's
  terminal rate is limited by `beginner` games that run to the tick limit;
  `rush` games terminate much more often. Use explicit `opponent_weights`.
- `conservative` visibility masks enemy/resource channels, but strict historical
  player-view memory is still missing. The recorder stores the raw serializer
  tensor; the dataset applies a visibility transform at load time. Do not claim
  strict partial observability until a frozen player-view representation is
  implemented.
- Existing v1/v2 episodes do not contain the new `production` context; only
  newly collected episodes do.

## Files

| File | Purpose |
|---|---|
| `openra_env/jepa/recording.py` | v2 recorder, atomic shards, entities/rewards |
| `openra_env/jepa/dataset.py` | v2 sequence dataset + action featurization |
| `openra_env/jepa/model.py` | encoder, action encoder, predictor, VICReg |
| `openra_env/jepa/train.py` | training, EMA, probe, diagnostics |
| `openra_env/jepa/reporting.py` | shared report protocol/source-hash checks |
| `openra_env/jepa/collection/adapter.py` | one-session collection API |
| `openra_env/jepa/collection/policies.py` | scripted policy variants |
| `openra_env/jepa/collection/runner.py` | parallel task runner |
| `openra_env/jepa/collection/tasks.py` | task generation/status/resume |
| `openra_env/jepa/collection/validation.py` | integrity + coverage checks |
| `openra_env/jepa/collection/manifests.py` | episode index + splits |
| `scripts/collect_jepa.py` | collection CLI |
| `scripts/validate_jepa_dataset.py` | validation CLI |
| `scripts/summarize_jepa_dataset.py` | summary CLI |
| `scripts/train_jepa.py` | training CLI |
| `scripts/eval_jepa_ab.py` | held-out action vs no-action comparison |
| `scripts/eval_jepa_baseline.py` | independent ridge state/action baseline |
| `scripts/eval_jepa_mlp.py` | independent MLP state/action baseline |
| `scripts/compare_jepa_baselines.py` | JEPA vs ridge vs MLP by horizon |
| `scripts/summarize_jepa_baselines.py` | matched baseline seed/cell/provenance summary |
| `scripts/compare_jepa_budgets.py` | actual-step budget comparison on validation |
| `scripts/summarize_jepa_budgets.py` | three-seed budget aggregation with recomputation |
| `scripts/compare_jepa_ablations.py` | same-budget architecture-ablation comparison |
| `scripts/summarize_jepa_ab.py` | aggregate A/B evals across seeds |
| `tests/test_jepa_eval.py` | evaluator weighting/shuffle/control regressions |
| `tests/test_jepa_collection.py` | collection, quarantine, weighting, coverage-gate regressions |
| `examples/config-jepa-collection-vehicle.yaml` | vehicle batch + coverage gate |
| `examples/config-jepa-collection-vehicle-terminal.yaml` | rush-weighted terminal batch |
