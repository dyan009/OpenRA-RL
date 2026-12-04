#!/usr/bin/env python3
"""Independent ridge baseline for structured next-state prediction.

For each horizon this fits two linear models on the training split:

* state only: ``y_t -> y_{t+h}``;
* state + action: ``[y_t, action summaries] -> y_{t+h}``.

Both predict a delta from the current state, so zero delta is exactly the
persistence baseline. The script reports held-out MSE, persistence ratios and
per-category results. It does not use the JEPA checkpoint's weights, only its
normalization statistics, so it is an independent check on action usefulness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from openra_env.jepa.collection.validation import dataset_fingerprint
from openra_env.jepa.dataset import JEPATrajectoryDataset
from openra_env.jepa.reporting import execution_environment

CATEGORIES = ("move", "combat", "economy")

# Offsets into the command feature vector.
N_ACTIONS = 23
HAS_TARGET = 151
TARGET_X = 153
TARGET_Y = 154
ACTOR_HP = 189
ACTOR_X = 190
ACTOR_Y = 191
TARGET_HP = 193
TARGET_ENTITY_X = 194
TARGET_ENTITY_Y = 195
REL_X = 196
REL_Y = 197


def load_checkpoint(path: str) -> dict:
    return torch.load(
        Path(path).expanduser() / "last.pt", map_location="cpu", weights_only=False
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_signature(data: str) -> dict:
    """Fingerprint both manifests and the complete episode-file inventory.

    The manifest-only signature cannot detect an edited shard or an added
    episode. Baselines are evidence only when they record the same content
    digest as the JEPA evaluation they are compared with.
    """
    root = Path(data).expanduser().resolve()
    fingerprint = dataset_fingerprint(root)
    files = {
        name: fingerprint.get(name)
        for name in (
            "splits/train.json",
            "splits/val.json",
            "splits/test.json",
            "episode_index.jsonl",
            "dataset_meta.json",
        )
    }
    return {
        "data_root": str(root),
        "files": files,
        "fingerprint_version": fingerprint.get("__fingerprint_version__"),
        "episode_content_sha256": fingerprint.get("__episode_content_sha256__"),
    }


def environment_signature() -> dict:
    return execution_environment(
        ROOT,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
    )


def script_signature() -> dict:
    """Record the baseline/evaluator source used to produce a report."""
    paths = (
        ROOT / "scripts" / "eval_jepa_baseline.py",
        ROOT / "scripts" / "eval_jepa_mlp.py",
        ROOT / "scripts" / "compare_jepa_baselines.py",
        ROOT / "openra_env" / "jepa" / "dataset.py",
        ROOT / "openra_env" / "jepa" / "reporting.py",
        ROOT / "openra_env" / "jepa" / "collection" / "validation.py",
    )
    return {
        str(path.relative_to(ROOT)): _sha256_file(path)
        for path in paths
        if path.exists()
    }


def normalization_signature(checkpoint: dict) -> dict:
    signature = {}
    for key in ("scalar_mean", "scalar_std", "derived_mean", "derived_std"):
        value = checkpoint.get(key)
        if value is None:
            signature[key] = None
            continue
        array = np.asarray(value, dtype=np.float32)
        signature[key] = {
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "shape": list(array.shape),
        }
    return signature


def make_dataset(
    data: str,
    split: str,
    ckpt: dict,
    args: argparse.Namespace,
) -> JEPATrajectoryDataset:
    train_args = ckpt["args"]
    min_commands = getattr(args, "min_command_transitions", None)
    if min_commands is None:
        min_commands = train_args.get("min_command_transitions", 0)
    return JEPATrajectoryDataset(
        data,
        seq_len=args.seq_len or train_args["seq_len"],
        image_size=args.image_size or train_args["image_size"],
        split=split,
        frame_stride=train_args.get("frame_stride", 1),
        visibility_mode=train_args.get("visibility_mode", "raw"),
        require_commands=args.require_commands,
        min_command_transitions=int(min_commands),
        action_context_mode=train_args.get("action_context_mode", "teacher"),
        scalar_mean=np.asarray(ckpt["scalar_mean"], dtype=np.float32),
        scalar_std=np.asarray(ckpt["scalar_std"], dtype=np.float32),
        derived_mean=(
            np.asarray(ckpt["derived_mean"], dtype=np.float32)
            if ckpt.get("derived_mean") is not None
            else None
        ),
        derived_std=(
            np.asarray(ckpt["derived_std"], dtype=np.float32)
            if ckpt.get("derived_std") is not None
            else None
        ),
    )


def action_summary(actions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compact per-step summary of a variable-length command set.

    ``actions`` is (B, K, M, F) and ``mask`` is (B, K, M). Returns (B, K, 36).
    """
    valid = mask.unsqueeze(-1).to(actions.dtype)
    count = valid.sum(dim=2).clamp(min=1.0)

    def mean_at(index: int) -> torch.Tensor:
        return (actions[..., index] * valid[..., 0]).sum(dim=2) / count[..., 0]

    summaries = [mean_at(i) for i in range(N_ACTIONS)]
    summaries.extend(
        [
            mean_at(HAS_TARGET),
            mean_at(TARGET_X),
            mean_at(TARGET_Y),
            mean_at(ACTOR_HP),
            mean_at(ACTOR_X),
            mean_at(ACTOR_Y),
            mean_at(TARGET_HP),
            mean_at(TARGET_ENTITY_X),
            mean_at(TARGET_ENTITY_Y),
            mean_at(REL_X),
            mean_at(REL_Y),
        ]
    )
    return torch.stack(summaries, dim=-1)


def _phase_for(
    start: int,
    ticks: np.ndarray,
    meta: dict,
) -> str:
    start_tick = int(ticks[start])
    episode_start = int(meta.get("start_tick", 0) or 0)
    episode_end = int(meta.get("end_tick", 0) or 0)
    if episode_end > episode_start:
        fraction = (start_tick - episode_start) / max(
            1, episode_end - episode_start
        )
    else:
        fraction = start / max(1, len(ticks) - 1)
    return "early" if fraction < 1 / 3 else "mid" if fraction < 2 / 3 else "late"


def select_sequences(
    dataset: JEPATrajectoryDataset,
    max_sequences: int,
    seed: int = 0,
) -> tuple[list[int], dict]:
    """Select an exact, deterministic, episode/phase-stratified subset.

    The old prefix collector covered only the first episodes. This helper first
    guarantees one sequence per episode, then balances early/mid/late phases
    while round-robining episodes. It never exceeds ``max_sequences``.
    """
    available = len(dataset.index)
    requested = int(max_sequences)
    if requested <= 0 or requested >= available:
        selected = list(range(available))
        return selected, {
            "method": "all",
            "phase_counts": {},
            "episodes_available": len(dataset.episodes),
            "episodes_selected": len(
                {dataset.index[position][0].episode for position in selected}
            ),
        }

    by_episode: dict[str, list[tuple[int, str]]] = {}
    tick_cache: dict[Path, np.ndarray] = {}
    for position, (shard, start, meta) in enumerate(dataset.index):
        if shard.path not in tick_cache:
            tick_cache[shard.path] = np.load(
                shard.path / "state_ticks.npy", mmap_mode="r"
            )
        phase = _phase_for(start, tick_cache[shard.path], meta)
        by_episode.setdefault(shard.episode, []).append((position, phase))

    phase_order = ("early", "mid", "late")
    queues: dict[tuple[str, str], list[int]] = {}
    for episode, rows in by_episode.items():
        for phase in phase_order:
            # Keep all valid starts: agent trajectories provide many overlapping
            # windows, and the exact cap must not silently shrink the baseline
            # training view to a small fraction of the requested sample count.
            positions = [position for position, value in rows if value == phase]
            episode_seed = int.from_bytes(
                hashlib.sha256(episode.encode("utf-8")).digest()[:8], "little"
            )
            rng = np.random.default_rng(seed ^ episode_seed)
            rng.shuffle(positions)
            queues[(episode, phase)] = positions

    episodes = sorted(by_episode)
    selected: list[int] = []
    phase_counts = {phase: 0 for phase in phase_order}
    # Guarantee coverage of every episode when the budget permits. If the
    # budget is smaller than the episode count, spread it evenly instead of
    # taking only the first episodes.
    if requested >= len(episodes):
        first_pass = episodes
    else:
        first_pass = [
            episodes[index]
            for index in np.linspace(
                0, len(episodes) - 1, requested, dtype=int
            )
        ]
    for episode_index, episode in enumerate(first_pass):
        for offset in range(len(phase_order)):
            phase = phase_order[(episode_index + offset) % len(phase_order)]
            queue = queues[(episode, phase)]
            if queue:
                selected.append(queue.pop(0))
                phase_counts[phase] += 1
                break
        if len(selected) >= requested:
            break

    phase_cursor = {phase: 0 for phase in phase_order}
    while len(selected) < requested:
        available_phases = [
            phase
            for phase in phase_order
            if any(queues[(episode, phase)] for episode in episodes)
        ]
        if not available_phases:
            break
        phase = min(available_phases, key=lambda item: phase_counts[item])
        found = False
        for _ in range(len(episodes)):
            episode = episodes[phase_cursor[phase] % len(episodes)]
            phase_cursor[phase] += 1
            queue = queues[(episode, phase)]
            if not queue:
                continue
            selected.append(queue.pop(0))
            phase_counts[phase] += 1
            found = True
            break
        if not found:
            break

    return sorted(selected), {
        "method": "episode_phase_round_robin",
        "phase_counts": phase_counts,
        "episodes_available": len(episodes),
        "episodes_selected": len(
            {dataset.index[position][0].episode for position in selected}
        ),
    }


def collect(
    dataset: JEPATrajectoryDataset,
    max_samples: int,
    selection_seed: int = 0,
) -> dict:
    selected, selection = select_sequences(
        dataset, max_samples, seed=selection_seed
    )
    subset = Subset(dataset, selected)
    loader = DataLoader(subset, batch_size=64, shuffle=False)
    states, action_features, targets, flags, episodes = [], [], [], [], []
    collected = 0
    for batch in loader:
        scalars = batch["scalars"]
        derived = batch["derived"]
        state = torch.cat([scalars[:, 0], derived[:, 0]], dim=-1)
        target = torch.cat([scalars[:, 1:], derived[:, 1:]], dim=-1)
        actions = action_summary(batch["actions"], batch["action_mask"])
        # Append command count and dt because they change the transition size.
        extra = torch.stack(
            [batch["n_commands"], torch.log1p(batch["dt"]) / 6.0], dim=-1
        )
        actions = torch.cat([actions, extra], dim=-1)
        states.append(state)
        action_features.append(actions)
        targets.append(target)
        flags.append(batch["command_flags"])
        episodes.extend(str(name) for name in batch["episode"])
        collected += state.shape[0]
    if not states:
        return {
            "state": torch.zeros(0, 1),
            "actions": torch.zeros(0, 0, 1),
            "targets": torch.zeros(0, 0, 1),
            "flags": torch.zeros(0, 3),
            "episodes": [],
            "selection": {
                **selection,
                "available": len(dataset.index),
                "requested": int(max_samples),
                "selected": 0,
                "index_sha256": None,
            },
        }
    index_digest = hashlib.sha256(
        ",".join(str(index) for index in selected).encode("ascii")
    ).hexdigest()
    return {
        "state": torch.cat(states, dim=0),
        "actions": torch.cat(action_features, dim=0),
        "targets": torch.cat(targets, dim=0),
        "flags": torch.cat(flags, dim=0),
        "episodes": episodes,
        "selection": {
            **selection,
            "available": len(dataset.index),
            "requested": int(max_samples),
            "selected": int(collected),
            "index_sha256": index_digest,
        },
    }


def fit_ridge(x: torch.Tensor, y: torch.Tensor, ridge: float) -> torch.Tensor:
    x = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1).double()
    gram = x.t() @ x
    gram += ridge * torch.eye(gram.shape[0], dtype=gram.dtype)
    return torch.linalg.solve(gram, x.t() @ y.double())


def predict(
    x: torch.Tensor, weights: torch.Tensor, state: torch.Tensor
) -> torch.Tensor:
    x = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1).double()
    delta = x @ weights
    return state.double() + delta


def evaluate_horizon(
    prediction: torch.Tensor,
    target: torch.Tensor,
    state: torch.Tensor,
    flags: torch.Tensor,
) -> dict:
    mse = (prediction - target).pow(2).mean()
    persistence = (state - target).pow(2).mean()
    result = {
        "model": float(mse),
        "persistence": float(persistence),
        "ratio": float(mse / max(persistence, 1e-12)),
    }
    for i, name in enumerate(CATEGORIES):
        selected = flags[:, i] > 0.5
        if not selected.any():
            continue
        result[f"{name}_model"] = float(
            (prediction[selected] - target[selected]).pow(2).mean()
        )
        result[f"{name}_persistence"] = float(
            (state[selected] - target[selected]).pow(2).mean()
        )
        result[f"{name}_samples"] = int(selected.sum())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ridge baseline for JEPA data")
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True, help="Checkpoint providing normalization")
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--seq-len", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--require-commands", action="store_true")
    parser.add_argument(
        "--min-command-transitions",
        type=int,
        default=None,
        help="Override the checkpoint's per-sequence command threshold",
    )
    parser.add_argument("--max-train", type=int, default=20000)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    ckpt = load_checkpoint(args.run)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    data = {}
    for split in splits:
        dataset = make_dataset(args.data, split, ckpt, args)
        data[split] = collect(
            dataset, args.max_train, selection_seed=args.selection_seed
        )
        selection = data[split]["selection"]
        print(
            f"{split}: {data[split]['state'].shape[0]} sequences, "
            f"{data[split]['targets'].shape[1]} horizons, "
            f"{selection['episodes_selected'] or 0}/"
            f"{selection['episodes_available']} episodes selected"
        )

    train = data["train"]
    if train["state"].shape[0] == 0:
        raise RuntimeError("Training split is empty")
    k = train["targets"].shape[1]
    min_commands = (
        args.min_command_transitions
        if args.min_command_transitions is not None
        else ckpt["args"].get("min_command_transitions", 0)
    )
    report = {"horizons": k, "splits": {}}
    report["protocol"] = {
        "data": data_signature(args.data),
        "normalization": normalization_signature(ckpt),
        "seq_len": args.seq_len or ckpt["args"]["seq_len"],
        "image_size": args.image_size or ckpt["args"]["image_size"],
        "require_commands": bool(args.require_commands),
        "action_context_mode": ckpt["args"].get(
            "action_context_mode", "teacher"
        ),
        "visibility_mode": ckpt["args"].get("visibility_mode", "raw"),
        "min_command_transitions": int(min_commands),
        "frame_stride": ckpt["args"].get("frame_stride", 1),
        "max_train": args.max_train,
        "selection_seed": args.selection_seed,
        "training_view": train["selection"],
        "baseline_sources": script_signature(),
        "environment": environment_signature(),
        "device": "cpu",
        "ridge": args.ridge,
        "model": "ridge",
    }
    for split in splits:
        report["splits"][split] = {}

    for horizon in range(1, k + 1):
        action_train = train["actions"][:, :horizon].flatten(1)
        # dt is the last action-summary column. A state-only baseline that omits
        # it cannot isolate the effect of commands from the effect of longer
        # transitions, so fit a dt-matched state baseline as well.
        dt_train = train["actions"][:, :horizon, -1]
        state_train = train["state"]
        target_train = train["targets"][:, horizon - 1]
        y_train = target_train - state_train

        state_model = fit_ridge(state_train, y_train, args.ridge)
        state_dt_model = fit_ridge(
            torch.cat([state_train, dt_train], dim=1), y_train, args.ridge
        )
        action_model = fit_ridge(
            torch.cat([state_train, action_train], dim=1), y_train, args.ridge
        )

        for split in splits:
            split_data = data[split]
            if split_data["state"].shape[0] == 0:
                continue
            state_eval = split_data["state"]
            target_eval = split_data["targets"][:, horizon - 1]
            action_eval = split_data["actions"][:, :horizon].flatten(1)
            dt_eval = split_data["actions"][:, :horizon, -1]
            state_prediction = predict(state_eval, state_model, state_eval)
            state_dt_prediction = predict(
                torch.cat([state_eval, dt_eval], dim=1),
                state_dt_model,
                state_eval,
            )
            action_prediction = predict(
                torch.cat([state_eval, action_eval], dim=1),
                action_model,
                state_eval,
            )
            state_dt_metrics = evaluate_horizon(
                state_dt_prediction,
                target_eval,
                state_eval,
                split_data["flags"],
            )
            action_metrics = evaluate_horizon(
                action_prediction,
                target_eval,
                state_eval,
                split_data["flags"],
            )
            entry = {
                "state_only": evaluate_horizon(
                    state_prediction,
                    target_eval,
                    state_eval,
                    split_data["flags"],
                ),
                "state_dt": state_dt_metrics,
                "state_action": action_metrics,
            }
            entry["action_gain"] = (
                entry["state_only"]["model"] - action_metrics["model"]
            ) / max(entry["state_only"]["model"], 1e-12)
            entry["action_gain_dt_matched"] = (
                state_dt_metrics["model"] - action_metrics["model"]
            ) / max(state_dt_metrics["model"], 1e-12)

            # Episode-level gains avoid treating overlapping windows as
            # independent samples when reporting uncertainty.
            state_per = (state_prediction - target_eval).pow(2).mean(dim=1)
            state_dt_per = (state_dt_prediction - target_eval).pow(2).mean(dim=1)
            action_per = (action_prediction - target_eval).pow(2).mean(dim=1)
            by_episode: dict[str, list[int]] = {}
            for index, episode in enumerate(split_data["episodes"]):
                by_episode.setdefault(episode, []).append(index)
            episode_rows = []
            for episode, indices in sorted(by_episode.items()):
                index_tensor = torch.tensor(indices, dtype=torch.long)
                state_loss = float(state_per[index_tensor].mean())
                state_dt_loss = float(state_dt_per[index_tensor].mean())
                action_loss = float(action_per[index_tensor].mean())
                episode_rows.append(
                    {
                        "episode": episode,
                        "samples": len(indices),
                        "state_only": state_loss,
                        "state_dt": state_dt_loss,
                        "state_action": action_loss,
                        "action_gain": (state_loss - action_loss)
                        / max(state_loss, 1e-12),
                        "action_gain_dt_matched": (state_dt_loss - action_loss)
                        / max(state_dt_loss, 1e-12),
                    }
                )
            if episode_rows:
                entry["per_episode"] = episode_rows
                entry["action_gain_dt_matched_mean"] = float(
                    sum(row["action_gain_dt_matched"] for row in episode_rows)
                    / len(episode_rows)
                )
            report["splits"][split][f"h{horizon}"] = entry

    for split in splits:
        if split == "train":
            continue
        print(f"\n[{split}]")
        for horizon in range(1, k + 1):
            entry = report["splits"][split][f"h{horizon}"]
            print(
                f"  h{horizon}: persistence={entry['state_only']['persistence']:.5f} "
                f"state={entry['state_only']['model']:.5f} "
                f"(ratio {entry['state_only']['ratio']:.3f}) "
                f"state+dt={entry['state_dt']['model']:.5f} "
                f"(ratio {entry['state_dt']['ratio']:.3f}) "
                f"state+action+dt={entry['state_action']['model']:.5f} "
                f"(ratio {entry['state_action']['ratio']:.3f}) "
                f"action gain={entry['action_gain']:+.2%} "
                f"dt-matched action gain={entry['action_gain_dt_matched']:+.2%} "
                f"episode mean={entry.get('action_gain_dt_matched_mean', 0):+.2%}"
            )
            for name in CATEGORIES:
                key = f"{name}_model"
                if key not in entry["state_action"]:
                    continue
                state_value = entry["state_only"].get(key)
                action_value = entry["state_action"][key]
                if state_value is None:
                    continue
                gain = (state_value - action_value) / max(state_value, 1e-12)
                print(
                    f"    {name:7s} state={state_value:.5f} "
                    f"state+action={action_value:.5f} gain={gain:+.2%}"
                )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
