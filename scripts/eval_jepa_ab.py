#!/usr/bin/env python3
"""Compare action-conditioned and no-action JEPA runs on held-out splits.

The evaluator reports two structured protocols:

* teacher-forced one-step prediction, where each step receives the real current
  state (useful as a diagnostic, not as a planning claim);
* open-loop rollout, where the model continues from its own predicted latent
  and structured state.

The open-loop numbers are the primary evidence for action-conditioned dynamics.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from openra_env.jepa.collection.validation import dataset_fingerprint
from openra_env.jepa.dataset import JEPATrajectoryDataset
from openra_env.jepa.model import JEPA
from openra_env.jepa.reporting import execution_environment

CATEGORIES = ("move", "combat", "economy")
# Offsets into the 22 normalized scalars + 39 derived features.
TARGET_GROUPS = {
    "scalars": list(range(0, 22)),
    "own_units": list(range(22, 28)),
    "own_buildings": list(range(28, 35)),
    "enemy_units": list(range(35, 39)),
    "enemy_buildings": list(range(39, 43)),
    "production": list(range(43, 48)),
    "unit_types": list(range(48, 59)),
    "combat": list(range(59, 61)),
}
STRUCTURED_KEYS = (
    "aux_teacher",
    "aux_open_loop",
    "aux_teacher_zero",
    "aux_open_loop_zero",
    "aux_open_loop_shuffled",
    "direct",
    "direct_zero",
    "direct_shuffled",
    "structured_persistence",
    "structured_initial_persistence",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _data_signature(data_root: Path) -> dict:
    """Fingerprint manifests and the complete episode-file inventory."""
    fingerprint = dataset_fingerprint(data_root)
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
        "data_root": str(data_root),
        "files": files,
        "fingerprint_version": fingerprint.get("__fingerprint_version__"),
        "episode_content_sha256": fingerprint.get("__episode_content_sha256__"),
    }


def _evaluator_sources() -> dict:
    """Record the evaluator/reporting source that produced this report."""
    names = (
        "scripts/eval_jepa_ab.py",
        "scripts/summarize_jepa_ab.py",
        "scripts/compare_jepa_baselines.py",
        "openra_env/jepa/dataset.py",
        "openra_env/jepa/model.py",
        "openra_env/jepa/reporting.py",
        "openra_env/jepa/collection/validation.py",
    )
    return {
        name: _sha256_file(ROOT / name)
        for name in names
        if (ROOT / name).exists()
    }


def _normalization_signature(checkpoint: dict) -> dict:
    """Return stable hashes for the normalization arrays that define targets."""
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


def check_pair_compatibility(action_ckpt: dict, noaction_ckpt: dict) -> None:
    """Fail when the two runs do not define the same targets or protocol."""
    action_args = action_ckpt["args"]
    noaction_args = noaction_ckpt["args"]
    ignored = {"output", "zero_actions"}
    differences = {
        key: [action_args.get(key), noaction_args.get(key)]
        for key in sorted(set(action_args) | set(noaction_args))
        if key not in ignored and action_args.get(key) != noaction_args.get(key)
    }
    if differences:
        raise SystemExit(
            "Action and no-action checkpoints use different protocols: "
            f"{differences}"
        )
    action_norm = _normalization_signature(action_ckpt)
    noaction_norm = _normalization_signature(noaction_ckpt)
    if action_norm != noaction_norm:
        raise SystemExit(
            "Action and no-action checkpoints use different normalization: "
            f"action={action_norm} noaction={noaction_norm}"
        )

    def split_hashes(checkpoint: dict) -> dict:
        hashes = (checkpoint.get("run_meta") or {}).get("protocol_hashes") or {}
        return {
            split: hashes.get(f"split_{split}")
            for split in ("train", "val", "test")
            if hashes.get(f"split_{split}")
        }

    action_splits = split_hashes(action_ckpt)
    noaction_splits = split_hashes(noaction_ckpt)
    if (
        action_splits
        and noaction_splits
        and action_splits != noaction_splits
    ):
        raise SystemExit(
            "Action and no-action checkpoints used different split manifests: "
            f"action={action_splits} noaction={noaction_splits}"
        )


def source_drift(action_ckpt: dict, noaction_ckpt: dict) -> dict:
    """Return source files whose hashes differ within an attempted A/B pair."""
    def hashes(checkpoint: dict) -> dict:
        protocol = (checkpoint.get("run_meta") or {}).get("protocol_hashes") or {}
        return {
            key: value
            for key, value in protocol.items()
            if key.startswith("source_") and value
        }

    action_hashes = hashes(action_ckpt)
    noaction_hashes = hashes(noaction_ckpt)
    if not action_hashes or not noaction_hashes:
        return {}
    return {
        key: [action_hashes.get(key), noaction_hashes.get(key)]
        for key in sorted(set(action_hashes) | set(noaction_hashes))
        if action_hashes.get(key) != noaction_hashes.get(key)
    }


def checkpoint_source_hashes(checkpoint: dict) -> dict:
    protocol = (checkpoint.get("run_meta") or {}).get("protocol_hashes") or {}
    return {
        key: value
        for key, value in protocol.items()
        if key.startswith("source_") and value
    }


def load_run(path: str, device: torch.device):
    checkpoint = torch.load(
        Path(path).expanduser() / "last.pt", map_location="cpu", weights_only=False
    )
    args = checkpoint["args"]
    model = JEPA(
        embed_dim=args["embed_dim"],
        width=args["width"],
        aux_use_latent=args.get("aux_use_latent", True),
        use_aux_gate=args.get("aux_gate", False),
    ).to(device)
    state = checkpoint["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_aux_gate = [key for key in missing if key == "aux_gate"]
    missing_direct = [key for key in missing if key.startswith("direct_head.")]
    remaining = set(missing) - set(missing_aux_gate) - set(missing_direct)
    if unexpected or remaining:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={sorted(remaining)} "
            f"unexpected={unexpected}"
        )
    if missing_aux_gate:
        # Checkpoints from before the per-feature gate used the raw delta.
        with torch.no_grad():
            model.aux_gate.fill_(10.0)
    model.eval()
    return model, args, checkpoint


def make_dataset(
    data: str, split: str, ckpt: dict, args: argparse.Namespace
) -> JEPATrajectoryDataset:
    train_args = ckpt["args"]
    return JEPATrajectoryDataset(
        data,
        seq_len=args.seq_len or train_args["seq_len"],
        image_size=args.image_size or train_args["image_size"],
        split=split,
        frame_stride=train_args.get("frame_stride", 1),
        visibility_mode=args.visibility_mode
        or train_args.get("visibility_mode", "raw"),
        require_commands=args.require_commands,
        min_command_transitions=args.min_command_transitions,
        action_context_mode=(
            args.action_context_mode
            or train_args.get("action_context_mode", "teacher")
        ),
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


def zero_actions(batch: dict) -> dict:
    batch = dict(batch)
    batch["actions"] = torch.zeros_like(batch["actions"])
    batch["action_mask"] = torch.zeros_like(batch["action_mask"])
    batch["n_commands"] = torch.zeros_like(batch["n_commands"])
    return batch


def _model_call(
    model, batch: dict, open_loop: bool, direct: bool = False
):
    return model(
        batch["spatial"],
        batch["actions"],
        batch["action_mask"],
        batch["dt"],
        batch["n_commands"],
        batch["scalars"],
        batch["entities"],
        batch["entity_mask"],
        batch["derived"],
        return_aux=True,
        return_direct=direct,
        open_loop=open_loop,
    )


def _target_group_summary(group_totals: dict) -> dict:
    """Summarize per-model target groups and the same-model zero ablation."""
    result = {}
    for name, values in group_totals.items():
        count = max(1, values["n"])
        action = values["action_open_loop"] / count
        same_model_zero = values["same_model_zero_open_loop"] / count
        initial = values["initial_persistence"] / count
        result[name] = {
            "action_open_loop": action,
            "same_model_zero_open_loop": same_model_zero,
            "action_teacher": values["action_teacher"] / count,
            "initial_persistence": initial,
            "action_gain_vs_same_model_zero": (same_model_zero - action)
            / max(same_model_zero, 1e-12),
            "action_over_initial": action / max(initial, 1e-12),
        }
    return result


def combine_target_groups(action_groups: dict, noaction_groups: dict) -> dict:
    """Add the independent no-action model to the action model's groups.

    ``action_groups`` must come from the action model and
    ``noaction_groups`` from the separately trained zero-action model. The
    same-model zero ablation is already inside ``action_groups``.
    """
    combined = {}
    for name, values in action_groups.items():
        baseline = noaction_groups.get(name)
        independent = (
            baseline.get("action_open_loop") if isinstance(baseline, dict) else None
        )
        entry = dict(values)
        entry["independent_noaction_open_loop"] = independent
        entry["action_gain_vs_independent"] = (
            (independent - values["action_open_loop"])
            / max(independent, 1e-12)
            if independent is not None
            else None
        )
        combined[name] = entry
    return combined


@torch.no_grad()
def evaluate(
    model,
    dataset,
    device,
    batch_size,
    zero_action_model: bool,
    shuffle_seed: int = 0,
) -> dict:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    base_dataset = dataset.dataset if isinstance(dataset, Subset) else dataset
    k = base_dataset.seq_len
    shuffle_generator = torch.Generator(device=device).manual_seed(shuffle_seed)
    totals = {
        "model": 0.0,
        "zero_actions": 0.0,
        "shuffled_actions": 0.0,
        "persistence": 0.0,
        "temporal": 0.0,
        "aux_teacher": 0.0,
        "aux_open_loop": 0.0,
        "aux_teacher_zero": 0.0,
        "aux_open_loop_zero": 0.0,
        "aux_teacher_shuffled": 0.0,
        "aux_open_loop_shuffled": 0.0,
        "direct": 0.0,
        "direct_zero": 0.0,
        "direct_shuffled": 0.0,
        "structured_persistence": 0.0,
        "structured_initial_persistence": 0.0,
        "batches": 0,
        "samples": 0,
    }
    categories = {
        name: {
            "model": 0.0,
            "zero_actions": 0.0,
            "aux_teacher": 0.0,
            "aux_open_loop": 0.0,
            "aux_teacher_zero": 0.0,
            "aux_open_loop_zero": 0.0,
            "aux_open_loop_shuffled": 0.0,
            "direct": 0.0,
            "direct_zero": 0.0,
            "direct_shuffled": 0.0,
            "n": 0,
        }
        for name in CATEGORIES
    }
    horizons = {key: torch.zeros(k, dtype=torch.float64) for key in STRUCTURED_KEYS}
    group_totals = {
        name: {
            "action_open_loop": 0.0,
            "same_model_zero_open_loop": 0.0,
            "action_teacher": 0.0,
            "initial_persistence": 0.0,
            "n": 0,
        }
        for name in TARGET_GROUPS
    }
    episode_totals: dict[str, dict[str, float]] = {}

    def per_horizon(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            F.mse_loss(prediction, target, reduction="none")
            .mean(dim=0)
            .mean(dim=-1)
            .double()
            .cpu()
        )

    for batch in loader:
        batch = {
            key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in batch.items()
        }
        action_batch = zero_actions(batch) if zero_action_model else batch
        (
            predictions,
            targets,
            _,
            aux_teacher,
            aux_targets,
            direct,
            _,
        ) = _model_call(model, action_batch, open_loop=False, direct=True)
        _, _, _, aux_open_loop, _ = _model_call(
            model, action_batch, open_loop=True
        )

        zero_batch = zero_actions(batch)
        (
            zero_predictions,
            _,
            _,
            zero_aux_teacher,
            _,
            direct_zero,
            _,
        ) = _model_call(model, zero_batch, open_loop=False, direct=True)
        _, _, _, zero_aux_open_loop, _ = _model_call(
            model, zero_batch, open_loop=True
        )

        # The shuffled control permutes whatever the model actually receives.
        # For the no-action model those actions are already zero, so permuting
        # the original batch here would silently leak real commands.
        perm = torch.randperm(
            action_batch["spatial"].shape[0],
            device=device,
            generator=shuffle_generator,
        )
        shuffled_batch = dict(action_batch)
        shuffled_batch["actions"] = action_batch["actions"][perm]
        shuffled_batch["action_mask"] = action_batch["action_mask"][perm]
        shuffled_batch["n_commands"] = action_batch["n_commands"][perm]
        # ``dt`` is intentionally not permuted: the action-order control must
        # hold the transition length fixed. Report teacher, open-loop and direct
        # shuffled losses so the diagnostic covers the claimed rollout modes.
        (
            shuffled_predictions,
            _,
            _,
            shuffled_aux,
            _,
            shuffled_direct,
            _,
        ) = _model_call(model, shuffled_batch, open_loop=False, direct=True)
        _, _, _, shuffled_aux_open_loop, _ = _model_call(
            model, shuffled_batch, open_loop=True
        )

        z_target = model.encode_state(
            batch["spatial"].flatten(0, 1),
            batch["scalars"].flatten(0, 1),
            batch["entities"].flatten(0, 1),
            batch["entity_mask"].flatten(0, 1),
            batch["derived"].flatten(0, 1),
            target=True,
        ).view(batch["spatial"].shape[0], batch["spatial"].shape[1], -1)
        target = z_target[:, 1:]
        structured = torch.cat([batch["scalars"], batch["derived"]], dim=-1)
        structured_target = structured[:, 1:]

        persistence = F.mse_loss(z_target[:, :1].expand_as(target), target)
        structured_persistence = F.mse_loss(structured[:, :-1], structured_target)
        structured_initial = F.mse_loss(
            structured[:, :1].expand_as(structured_target), structured_target
        )

        model_loss = F.mse_loss(predictions, target)
        zero_loss = F.mse_loss(zero_predictions, target)
        shuffled_loss = F.mse_loss(shuffled_predictions, target)
        aux_teacher_loss = F.mse_loss(aux_teacher, aux_targets)
        aux_open_loop_loss = F.mse_loss(aux_open_loop, aux_targets)
        aux_teacher_zero_loss = F.mse_loss(zero_aux_teacher, aux_targets)
        aux_open_loop_zero_loss = F.mse_loss(zero_aux_open_loop, aux_targets)
        aux_teacher_shuffled_loss = F.mse_loss(shuffled_aux, aux_targets)
        aux_open_loop_shuffled_loss = F.mse_loss(
            shuffled_aux_open_loop, aux_targets
        )
        direct_loss = F.mse_loss(direct, aux_targets)
        direct_zero_loss = F.mse_loss(direct_zero, aux_targets)
        direct_shuffled_loss = F.mse_loss(shuffled_direct, aux_targets)

        n = batch["spatial"].shape[0]
        values = {
            "model": model_loss,
            "zero_actions": zero_loss,
            "shuffled_actions": shuffled_loss,
            "persistence": persistence,
            "temporal": F.mse_loss(z_target[:, :-1], z_target[:, 1:]),
            "aux_teacher": aux_teacher_loss,
            "aux_open_loop": aux_open_loop_loss,
            "aux_teacher_zero": aux_teacher_zero_loss,
            "aux_open_loop_zero": aux_open_loop_zero_loss,
            "aux_teacher_shuffled": aux_teacher_shuffled_loss,
            "aux_open_loop_shuffled": aux_open_loop_shuffled_loss,
            "direct": direct_loss,
            "direct_zero": direct_zero_loss,
            "direct_shuffled": direct_shuffled_loss,
            "structured_persistence": structured_persistence,
            "structured_initial_persistence": structured_initial,
        }
        for key, value in values.items():
            totals[key] += float(value) * n
        totals["batches"] += 1
        totals["samples"] += n

        horizons["aux_teacher"] += per_horizon(aux_teacher, aux_targets) * n
        horizons["aux_open_loop"] += per_horizon(aux_open_loop, aux_targets) * n
        horizons["aux_teacher_zero"] += (
            per_horizon(zero_aux_teacher, aux_targets) * n
        )
        horizons["aux_open_loop_zero"] += (
            per_horizon(zero_aux_open_loop, aux_targets) * n
        )
        horizons["aux_open_loop_shuffled"] += (
            per_horizon(shuffled_aux_open_loop, aux_targets) * n
        )
        horizons["direct"] += per_horizon(direct, aux_targets) * n
        horizons["direct_zero"] += per_horizon(direct_zero, aux_targets) * n
        horizons["direct_shuffled"] += (
            per_horizon(shuffled_direct, aux_targets) * n
        )
        horizons["structured_persistence"] += (
            per_horizon(structured[:, :-1], structured_target) * n
        )
        horizons["structured_initial_persistence"] += (
            per_horizon(
                structured[:, :1].expand_as(structured_target),
                structured_target,
            )
            * n
        )

        for name, indices in TARGET_GROUPS.items():
            index = torch.tensor(indices, device=device)
            group_totals[name]["action_open_loop"] += (
                float(F.mse_loss(aux_open_loop[..., index], aux_targets[..., index]))
                * n
            )
            group_totals[name]["same_model_zero_open_loop"] += (
                float(
                    F.mse_loss(
                        zero_aux_open_loop[..., index],
                        aux_targets[..., index],
                    )
                )
                * n
            )
            group_totals[name]["action_teacher"] += (
                float(F.mse_loss(aux_teacher[..., index], aux_targets[..., index]))
                * n
            )
            group_totals[name]["initial_persistence"] += (
                float(
                    F.mse_loss(
                        structured[:, :1]
                        .expand_as(structured_target)[..., index],
                        structured_target[..., index],
                    )
                )
                * n
            )
            group_totals[name]["n"] += n

        model_per = F.mse_loss(predictions, target, reduction="none").mean(
            dim=(1, 2)
        )
        zero_per = F.mse_loss(zero_predictions, target, reduction="none").mean(
            dim=(1, 2)
        )
        aux_teacher_per = F.mse_loss(
            aux_teacher, aux_targets, reduction="none"
        ).mean(dim=(1, 2))
        aux_open_loop_per = F.mse_loss(
            aux_open_loop, aux_targets, reduction="none"
        ).mean(dim=(1, 2))
        aux_teacher_zero_per = F.mse_loss(
            zero_aux_teacher, aux_targets, reduction="none"
        ).mean(dim=(1, 2))
        aux_open_loop_zero_per = F.mse_loss(
            zero_aux_open_loop, aux_targets, reduction="none"
        ).mean(dim=(1, 2))
        aux_open_loop_shuffled_per = F.mse_loss(
            shuffled_aux_open_loop, aux_targets, reduction="none"
        ).mean(dim=(1, 2))
        direct_per = F.mse_loss(direct, aux_targets, reduction="none").mean(
            dim=(1, 2)
        )
        direct_zero_per = F.mse_loss(
            direct_zero, aux_targets, reduction="none"
        ).mean(dim=(1, 2))
        direct_shuffled_per = F.mse_loss(
            shuffled_direct, aux_targets, reduction="none"
        ).mean(dim=(1, 2))
        persistence_per = F.mse_loss(
            z_target[:, :1].expand_as(target), target, reduction="none"
        ).mean(dim=(1, 2))
        structured_persistence_per = F.mse_loss(
            structured[:, :-1], structured_target, reduction="none"
        ).mean(dim=(1, 2))
        structured_initial_per = F.mse_loss(
            structured[:, :1].expand_as(structured_target),
            structured_target,
            reduction="none",
        ).mean(dim=(1, 2))
        per_episode_keys = {
            "model": model_per,
            "persistence": persistence_per,
            "aux_teacher": aux_teacher_per,
            "aux_open_loop": aux_open_loop_per,
            "direct": direct_per,
            "structured_persistence": structured_persistence_per,
            "structured_initial_persistence": structured_initial_per,
        }
        for index, episode in enumerate(batch["episode"]):
            row = episode_totals.setdefault(
                str(episode),
                {"samples": 0.0, **{key: 0.0 for key in per_episode_keys}},
            )
            row["samples"] += 1
            for key, values in per_episode_keys.items():
                row[key] += float(values[index])

        flags = batch["command_flags"]
        for i, name in enumerate(CATEGORIES):
            selected = flags[:, i] > 0.5
            count = int(selected.sum())
            if not count:
                continue
            categories[name]["model"] += float(model_per[selected].sum())
            categories[name]["zero_actions"] += float(zero_per[selected].sum())
            categories[name]["aux_teacher"] += float(aux_teacher_per[selected].sum())
            categories[name]["aux_open_loop"] += float(
                aux_open_loop_per[selected].sum()
            )
            categories[name]["aux_teacher_zero"] += float(
                aux_teacher_zero_per[selected].sum()
            )
            categories[name]["aux_open_loop_zero"] += float(
                aux_open_loop_zero_per[selected].sum()
            )
            categories[name]["aux_open_loop_shuffled"] += float(
                aux_open_loop_shuffled_per[selected].sum()
            )
            categories[name]["direct"] += float(direct_per[selected].sum())
            categories[name]["direct_zero"] += float(
                direct_zero_per[selected].sum()
            )
            categories[name]["direct_shuffled"] += float(
                direct_shuffled_per[selected].sum()
            )
            categories[name]["n"] += count

    n = max(1, totals["samples"])
    result = {
        key: (value / n if key not in {"batches", "samples"} else value)
        for key, value in totals.items()
    }
    # Horizon curves use the same sample weighting as the scalar totals.
    result["horizons"] = {
        key: (value / n).tolist() for key, value in horizons.items()
    }
    result["action_gain_vs_zero"] = (
        (result["zero_actions"] - result["model"])
        / max(result["zero_actions"], 1e-12)
    )
    result["ratio_vs_persistence"] = result["model"] / max(
        result["persistence"], 1e-12
    )
    result["aux_teacher_gain_vs_zero"] = (
        (result["aux_teacher_zero"] - result["aux_teacher"])
        / max(result["aux_teacher_zero"], 1e-12)
    )
    result["aux_open_loop_gain_vs_zero"] = (
        (result["aux_open_loop_zero"] - result["aux_open_loop"])
        / max(result["aux_open_loop_zero"], 1e-12)
    )
    result["aux_teacher_over_persistence"] = result["aux_teacher"] / max(
        result["structured_persistence"], 1e-12
    )
    result["aux_open_loop_over_persistence"] = result["aux_open_loop"] / max(
        result["structured_persistence"], 1e-12
    )
    result["aux_open_loop_over_initial"] = result["aux_open_loop"] / max(
        result["structured_initial_persistence"], 1e-12
    )
    result["direct_over_initial"] = result["direct"] / max(
        result["structured_initial_persistence"], 1e-12
    )
    result["direct_gain_vs_zero"] = (
        (result["direct_zero"] - result["direct"])
        / max(result["direct_zero"], 1e-12)
    )
    result["aux_teacher_gain_vs_shuffled"] = (
        (result["aux_teacher_shuffled"] - result["aux_teacher"])
        / max(result["aux_teacher_shuffled"], 1e-12)
    )
    result["aux_open_loop_gain_vs_shuffled"] = (
        (result["aux_open_loop_shuffled"] - result["aux_open_loop"])
        / max(result["aux_open_loop_shuffled"], 1e-12)
    )
    result["direct_gain_vs_shuffled"] = (
        (result["direct_shuffled"] - result["direct"])
        / max(result["direct_shuffled"], 1e-12)
    )
    # The fair open-loop information baseline keeps the initial state and uses
    # only the supplied command sequence. Step-wise persistence sees every true
    # intermediate state, so it is not a like-for-like open-loop baseline.
    result["aux_open_loop_gain_vs_initial"] = 1.0 - (
        result["aux_open_loop"]
        / max(result["structured_initial_persistence"], 1e-12)
    )
    result["aux_teacher_gain_vs_initial"] = 1.0 - (
        result["aux_teacher"]
        / max(result["structured_initial_persistence"], 1e-12)
    )
    result["direct_gain_vs_initial"] = 1.0 - (
        result["direct"]
        / max(result["structured_initial_persistence"], 1e-12)
    )
    for name, values in categories.items():
        count = max(1, values["n"])
        result[f"{name}_model"] = values["model"] / count
        result[f"{name}_zero_actions"] = values["zero_actions"] / count
        result[f"{name}_aux_teacher"] = values["aux_teacher"] / count
        result[f"{name}_aux_open_loop"] = values["aux_open_loop"] / count
        result[f"{name}_aux_teacher_zero"] = values["aux_teacher_zero"] / count
        result[f"{name}_aux_open_loop_zero"] = values["aux_open_loop_zero"] / count
        result[f"{name}_aux_open_loop_shuffled"] = (
            values["aux_open_loop_shuffled"] / count
        )
        result[f"{name}_direct"] = values["direct"] / count
        result[f"{name}_direct_zero"] = values["direct_zero"] / count
        result[f"{name}_direct_shuffled"] = values["direct_shuffled"] / count
        result[f"{name}_samples"] = values["n"]
    result["target_groups"] = _target_group_summary(group_totals)
    episode_rows = []
    for episode, values in sorted(episode_totals.items()):
        count = max(1.0, values["samples"])
        row = {
            "episode": episode,
            "samples": int(values["samples"]),
            **{
                key: values[key] / count
                for key in per_episode_keys
            },
        }
        row["ratio_vs_persistence"] = row["model"] / max(
            row["persistence"], 1e-12
        )
        row["aux_open_loop_over_persistence"] = row[
            "aux_open_loop"
        ] / max(row["structured_persistence"], 1e-12)
        row["aux_open_loop_over_initial"] = row["aux_open_loop"] / max(
            row["structured_initial_persistence"], 1e-12
        )
        row["direct_over_initial"] = row["direct"] / max(
            row["structured_initial_persistence"], 1e-12
        )
        row["aux_open_loop_gain_vs_initial"] = 1.0 - (
            row["aux_open_loop"]
            / max(row["structured_initial_persistence"], 1e-12)
        )
        row["direct_gain_vs_initial"] = 1.0 - (
            row["direct"]
            / max(row["structured_initial_persistence"], 1e-12)
        )
        episode_rows.append(row)
    result["episode_rows"] = episode_rows
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare action and no-action JEPA checkpoints"
    )
    parser.add_argument("--action-run", required=True)
    parser.add_argument("--noaction-run", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--seq-len", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=0)
    parser.add_argument("--visibility-mode", default="")
    parser.add_argument(
        "--action-context-mode",
        choices=["teacher", "initial", "none"],
        default="",
        help="Override the checkpoint's action context mode",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--require-commands", action="store_true")
    parser.add_argument("--min-command-transitions", type=int, default=0)
    parser.add_argument("--per-episode", action="store_true")
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=0,
        help="Fixed seed for the shuffled-action control",
    )
    parser.add_argument(
        "--allow-invalid-open-loop",
        action="store_true",
        help=(
            "Allow open-loop numbers when actions were grounded in teacher "
            "state; results are marked invalid"
        ),
    )
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    action_model, _action_args, action_ckpt = load_run(args.action_run, device)
    noaction_model, _noaction_args, noaction_ckpt = load_run(
        args.noaction_run, device
    )
    check_pair_compatibility(action_ckpt, noaction_ckpt)
    drift = source_drift(action_ckpt, noaction_ckpt)
    if drift:
        print(
            "WARNING: action/no-action runs were trained from different source "
            f"files: {drift}. They are not a frozen-code A/B pair."
        )

    context_mode = (
        args.action_context_mode
        or action_ckpt["args"].get("action_context_mode", "teacher")
    )
    open_loop_valid = context_mode != "teacher"
    if not open_loop_valid and not args.allow_invalid_open_loop:
        raise SystemExit(
            "Refusing to report open-loop metrics with teacher-grounded "
            "actions: later action features contain true intermediate state. "
            "Use --action-context-mode initial or none, or pass "
            "--allow-invalid-open-loop to emit clearly invalid diagnostics."
        )
    if not open_loop_valid:
        print(
            "WARNING: action_context_mode=teacher; open-loop metrics leak "
            "future observations and must not be used as evidence."
        )

    report = {
        "protocol": {
            "action_context_mode": context_mode,
            "open_loop_valid": open_loop_valid,
            "shuffle_seed": args.shuffle_seed,
            "seq_len": args.seq_len or action_ckpt["args"]["seq_len"],
            "image_size": args.image_size or action_ckpt["args"]["image_size"],
            "visibility_mode": args.visibility_mode
            or action_ckpt["args"].get("visibility_mode", "raw"),
            "require_commands": bool(args.require_commands),
            "min_command_transitions": args.min_command_transitions,
            "frame_stride": action_ckpt["args"].get("frame_stride", 1),
            "normalization": _normalization_signature(action_ckpt),
            "data": _data_signature(Path(args.data).expanduser().resolve()),
            "source_drift": drift,
            "source_hashes": checkpoint_source_hashes(action_ckpt),
            "noaction_source_hashes": checkpoint_source_hashes(noaction_ckpt),
            "evaluator_sources": _evaluator_sources(),
            "environment": execution_environment(
                ROOT,
                torch_version=torch.__version__,
                cuda_version=torch.version.cuda,
            ),
            "action_seed": action_ckpt["args"].get("seed"),
            "noaction_seed": noaction_ckpt["args"].get("seed"),
            "action_run": str(Path(args.action_run).expanduser()),
            "noaction_run": str(Path(args.noaction_run).expanduser()),
        }
    }
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        dataset = make_dataset(args.data, split, action_ckpt, args)
        if len(dataset) == 0:
            report[split] = {"samples": 0}
            continue
        action_metrics = evaluate(
            action_model,
            dataset,
            device,
            args.batch_size,
            zero_action_model=False,
            shuffle_seed=args.shuffle_seed,
        )
        noaction_metrics = evaluate(
            noaction_model,
            dataset,
            device,
            args.batch_size,
            zero_action_model=True,
            shuffle_seed=args.shuffle_seed,
        )
        report[split] = {
            "samples": int(action_metrics["samples"]),
            "action": action_metrics,
            "noaction": noaction_metrics,
            "target_groups": combine_target_groups(
                action_metrics["target_groups"],
                noaction_metrics["target_groups"],
            ),
            "action_vs_noaction_aux_teacher": (
                noaction_metrics["aux_teacher"] - action_metrics["aux_teacher"]
            )
            / max(noaction_metrics["aux_teacher"], 1e-12),
            "action_vs_noaction_aux_open_loop": (
                noaction_metrics["aux_open_loop"] - action_metrics["aux_open_loop"]
            )
            / max(noaction_metrics["aux_open_loop"], 1e-12),
            "action_vs_noaction_direct": (
                noaction_metrics["direct"] - action_metrics["direct"]
            )
            / max(noaction_metrics["direct"], 1e-12),
        }
        # Cross-model raw latent MSE is not a common scoring scale. Report each
        # model's within-model persistence ratio instead of a latent "gain".
        print(
            f"[{split}] n={report[split]['samples']} | "
            f"latent action={action_metrics['model']:.6f} "
            f"noaction={noaction_metrics['model']:.6f} "
            f"ratios={action_metrics['ratio_vs_persistence']:.3f}/"
            f"{noaction_metrics['ratio_vs_persistence']:.3f}"
        )
        print(
            "  structured teacher-forced: "
            f"action={action_metrics['aux_teacher']:.5f} "
            f"noaction={noaction_metrics['aux_teacher']:.5f} "
            f"gain={report[split]['action_vs_noaction_aux_teacher']:+.2%} | "
            f"persistence={action_metrics['structured_persistence']:.5f} "
            f"ratio={action_metrics['aux_teacher_over_persistence']:.3f} | "
            f"gain vs initial={action_metrics['aux_teacher_gain_vs_initial']:+.2%}"
        )
        print(
            "  structured open-loop:     "
            f"action={action_metrics['aux_open_loop']:.5f} "
            f"independent_noaction={noaction_metrics['aux_open_loop']:.5f} "
            f"gain={report[split]['action_vs_noaction_aux_open_loop']:+.2%} | "
            f"same-model zero={action_metrics['aux_open_loop_zero']:.5f} "
            f"gain={action_metrics['aux_open_loop_gain_vs_zero']:+.2%} | "
            f"initial persistence={action_metrics['structured_initial_persistence']:.5f} "
            f"gain vs initial={action_metrics['aux_open_loop_gain_vs_initial']:+.2%}"
        )
        direct_trained = bool(action_ckpt["args"].get("direct_weight", 0))
        print(
            "  direct multi-horizon:     "
            f"action={action_metrics['direct']:.5f} "
            f"noaction={noaction_metrics['direct']:.5f} "
            f"gain={report[split]['action_vs_noaction_direct']:+.2%} | "
            f"initial persistence={action_metrics['structured_initial_persistence']:.5f} "
            f"ratio={action_metrics['direct_over_initial']:.3f}"
            + ("" if direct_trained else " (head not trained)")
        )
        print(
            "  direct MSE by horizon:    "
            + " ".join(
                f"{value:.5f}"
                for value in action_metrics["horizons"]["direct"]
            )
            + " | initial persistence: "
            + " ".join(
                f"{value:.5f}"
                for value in action_metrics["horizons"]["structured_initial_persistence"]
            )
        )
        print(
            "  shuffled-action control:  "
            f"open-loop={action_metrics['aux_open_loop_shuffled']:.5f} "
            f"gain_vs_shuffled={action_metrics['aux_open_loop_gain_vs_shuffled']:+.2%} | "
            f"direct={action_metrics['direct_shuffled']:.5f} "
            f"gain_vs_shuffled={action_metrics['direct_gain_vs_shuffled']:+.2%} "
            "(dt not shuffled)"
        )
        print(
            "  open-loop MSE by horizon: "
            + " ".join(
                f"{value:.5f}"
                for value in action_metrics["horizons"]["aux_open_loop"]
            )
            + " | persistence: "
            + " ".join(
                f"{value:.5f}"
                for value in action_metrics["horizons"]["structured_persistence"]
            )
        )
        for name in CATEGORIES:
            a = action_metrics[f"{name}_aux_open_loop"]
            b = noaction_metrics[f"{name}_aux_open_loop"]
            gain = (b - a) / max(b, 1e-12)
            direct_a = action_metrics[f"{name}_direct"]
            direct_b = noaction_metrics[f"{name}_direct"]
            direct_gain = (direct_b - direct_a) / max(direct_b, 1e-12)
            print(
                f"  {name:7s} n={action_metrics[f'{name}_samples']:5d} "
                f"open-loop action={a:.5f} noaction={b:.5f} gain={gain:+.2%} | "
                f"direct action={direct_a:.5f} noaction={direct_b:.5f} "
                f"gain={direct_gain:+.2%}"
            )
        print("  target groups (open-loop):")
        for name, values in report[split]["target_groups"].items():
            independent = values["independent_noaction_open_loop"]
            independent_gain = values["action_gain_vs_independent"]
            independent_text = (
                f"{independent:.5f}" if independent is not None else "n/a"
            )
            gain_text = (
                f"{independent_gain:+.2%}"
                if independent_gain is not None
                else "n/a"
            )
            print(
                f"    {name:16s} action={values['action_open_loop']:.5f} "
                f"independent={independent_text} "
                f"independent_gain={gain_text} "
                f"same_model_zero_gain="
                f"{values['action_gain_vs_same_model_zero']:+.2%} "
                f"over_initial={values['action_over_initial']:.3f}"
            )
        if args.per_episode:
            # Per-episode metrics are accumulated during the single full-split
            # pass above. Re-running the model per episode doubled evaluation
            # cost and produced a second, potentially different, forward pass.
            action_rows = {
                row["episode"]: row for row in action_metrics["episode_rows"]
            }
            noaction_rows = {
                row["episode"]: row for row in noaction_metrics["episode_rows"]
            }
            rows = []
            for episode in sorted(set(action_rows) & set(noaction_rows)):
                a = action_rows[episode]
                b = noaction_rows[episode]
                rows.append(
                    {
                        "episode": episode,
                        "seed": action_ckpt["args"].get("seed"),
                        "samples": int(a["samples"]),
                        "action": a["model"],
                        "noaction": b["model"],
                        "action_ratio_vs_persistence": a[
                            "ratio_vs_persistence"
                        ],
                        "noaction_ratio_vs_persistence": b[
                            "ratio_vs_persistence"
                        ],
                        "aux_teacher_gain": (
                            b["aux_teacher"] - a["aux_teacher"]
                        )
                        / max(b["aux_teacher"], 1e-12),
                        "aux_open_loop_gain": (
                            b["aux_open_loop"] - a["aux_open_loop"]
                        )
                        / max(b["aux_open_loop"], 1e-12),
                        "direct_gain": (
                            b["direct"] - a["direct"]
                        )
                        / max(b["direct"], 1e-12),
                        "open_loop_over_persistence": a[
                            "aux_open_loop_over_persistence"
                        ],
                        "open_loop_over_initial": a[
                            "aux_open_loop_over_initial"
                        ],
                        "open_loop_gain_vs_initial": a[
                            "aux_open_loop_gain_vs_initial"
                        ],
                        "direct_over_initial": a["direct_over_initial"],
                        "direct_gain_vs_initial": a["direct_gain_vs_initial"],
                    }
                )
            gains = [row["aux_open_loop_gain"] for row in rows]
            direct_gains = [row["direct_gain"] for row in rows]
            initial_gains = [row["open_loop_gain_vs_initial"] for row in rows]
            report[split]["per_episode"] = rows
            report[split]["per_episode_summary"] = {
                "episodes": len(rows),
                "open_loop_gain_mean": float(np.mean(gains)),
                "open_loop_gain_std": float(np.std(gains)),
                "open_loop_gain_min": float(np.min(gains)),
                "open_loop_gain_max": float(np.max(gains)),
                "open_loop_gain_positive": int(sum(g > 0 for g in gains)),
                "open_loop_gain_vs_initial_mean": float(np.mean(initial_gains)),
                "direct_gain_mean": float(np.mean(direct_gains)),
                "direct_gain_std": float(np.std(direct_gains)),
                "direct_gain_positive": int(sum(g > 0 for g in direct_gains)),
            }
            print(
                "  per-episode open-loop gain: "
                f"mean={np.mean(gains):+.1%}±{np.std(gains):.1%} "
                f"min={min(gains):+.1%} "
                f"median={sorted(gains)[len(gains) // 2]:+.1%} "
                f"max={max(gains):+.1%} "
                f"positive={sum(g > 0 for g in gains)}/{len(gains)}"
            )
            print(
                "  per-episode direct gain:    "
                f"mean={np.mean(direct_gains):+.1%}±{np.std(direct_gains):.1%} "
                f"min={min(direct_gains):+.1%} "
                f"median={sorted(direct_gains)[len(direct_gains) // 2]:+.1%} "
                f"max={max(direct_gains):+.1%} "
                f"positive={sum(g > 0 for g in direct_gains)}/{len(direct_gains)}"
            )
            print(
                "  per-episode vs initial:     "
                f"mean={np.mean(initial_gains):+.1%}±{np.std(initial_gains):.1%} "
                f"positive={sum(g > 0 for g in initial_gains)}/{len(initial_gains)}"
            )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
