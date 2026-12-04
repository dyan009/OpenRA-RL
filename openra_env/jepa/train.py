"""Train a small action-conditioned JEPA on recorded OpenRA trajectories.

Example::

    conda activate openrarl
    python scripts/train_jepa.py \
        --data ~/.openra-rl/trajectories \
        --output runs/jepa-openra \
        --epochs 20 --batch-size 64 --seq-len 4

The script trains in latent space (no pixel decoder), then fits a ridge
regression probe on frozen encoder features to check whether the latent state
contains economy / military information.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from openra_env.jepa.dataset import JEPATrajectoryDataset, probe_indices
from openra_env.jepa.model import JEPA, count_parameters, vicreg_loss
from openra_env.jepa.recording import SCALAR_KEYS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an action-conditioned JEPA on OpenRA trajectories")
    parser.add_argument("--data", required=True, help="Directory containing recorded episode folders")
    parser.add_argument("--output", default="runs/jepa-openra", help="Checkpoint / metrics directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=4, help="Predicted transitions per sample")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--frame-stride", type=int, default=1, help="Subsample sequence starts")
    parser.add_argument(
        "--visibility-mode",
        choices=["raw", "conservative"],
        default="raw",
        help="raw serializer tensor or conservative fog masking",
    )
    parser.add_argument(
        "--require-commands",
        action="store_true",
        help="Only sample sequences containing at least one command transition",
    )
    parser.add_argument(
        "--min-command-transitions",
        type=int,
        default=0,
        help="Minimum number of command transitions per sampled sequence",
    )
    parser.add_argument(
        "--zero-actions",
        action="store_true",
        help="Ablation: train the same model without command information",
    )
    parser.add_argument(
        "--action-context-mode",
        choices=["teacher", "initial", "none"],
        default="initial",
        help=(
            "Ground commands in the true current state (teacher; single-step only), "
            "the initial state (initial), or command-intrinsic fields only (none)"
        ),
    )
    parser.add_argument(
        "--open-loop-prob",
        type=float,
        default=0.25,
        help="Probability of training the structured head as an open-loop rollout",
    )
    parser.add_argument(
        "--delta-weight",
        type=float,
        default=0.0,
        help="L2 penalty on predicted structured state changes (persistence prior)",
    )
    parser.add_argument(
        "--structured-noise",
        type=float,
        default=0.0,
        help="Gaussian noise added to the structured state input during training",
    )
    parser.add_argument(
        "--aux-use-latent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feed the latent rollout into the structured prediction head",
    )
    parser.add_argument(
        "--aux-gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the per-feature structured delta gate",
    )
    parser.add_argument(
        "--gate-weight",
        type=float,
        default=0.0,
        help="L1 penalty on the per-feature structured delta gate",
    )
    parser.add_argument(
        "--direct-weight",
        type=float,
        default=0.0,
        help="Weight of direct multi-horizon structured prediction",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--var-weight", type=float, default=1.0)
    parser.add_argument("--cov-weight", type=float, default=0.04)
    parser.add_argument(
        "--aux-weight",
        type=float,
        default=0.5,
        help="Weight of next-state scalar/entity auxiliary prediction",
    )
    parser.add_argument("--ema", type=float, default=0.996)
    parser.add_argument(
        "--target-mode",
        choices=["ema", "online"],
        default="ema",
        help="EMA target encoder, or stop-gradient copy of the online encoder",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument(
        "--normalization-seed",
        type=int,
        default=0,
        help=(
            "Seed for normalization sampling. Keep this fixed across training "
            "seeds so raw MSEs remain comparable."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-steps", type=int, default=0, help="Debug: stop after N optimizer steps")
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--probe-samples", type=int, default=20000)
    parser.add_argument("--probe-ridge", type=float, default=1e-2)
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--no-diagnostics", action="store_true")
    parser.add_argument(
        "--allow-data-errors",
        action="store_true",
        help=(
            "Train despite errors in validation_report.json. Use only for "
            "diagnostics; coverage-invalid batches are not training-ready."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow reusing an output directory that already contains a run",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(root: Path) -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception as exc:
        return {"commit": None, "dirty": None, "error": str(exc)}


def _data_validation_errors(data_root: Path) -> list[str]:
    """Return reasons the dataset is not accepted for training.

    Training is fail-closed: a missing, stale or pre-v2 report is an error, and
    the coverage gate cannot be cleared by re-running validation with ``none``.
    """
    from openra_env.jepa.collection.validation import (
        REPORT_VERSION,
        dataset_fingerprint,
    )

    report_path = data_root / "validation_report.json"
    if not report_path.exists():
        return [
            "missing validation_report.json; run "
            "scripts/validate_jepa_dataset.py before training"
        ]
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"cannot read validation_report.json: {exc}"]
    if not isinstance(report, dict):
        return ["validation_report.json is not a JSON object"]

    errors = [str(error) for error in report.get("errors") or []]
    acceptance = report.get("acceptance")
    if not isinstance(acceptance, dict):
        errors.append(
            "validation_report.json has no acceptance block; re-run "
            "scripts/validate_jepa_dataset.py"
        )
    else:
        if acceptance.get("version") != REPORT_VERSION:
            errors.append(
                f"validation report acceptance version is "
                f"{acceptance.get('version')!r}, expected {REPORT_VERSION}"
            )
        if acceptance.get("training_ready") is not True:
            errors.append("validation acceptance says training_ready=false")
        if acceptance.get("integrity_ok") is not True:
            errors.append("validation acceptance says integrity_ok=false")
        if acceptance.get("coverage_ok") is not True:
            errors.append("validation acceptance says coverage_ok=false")
        if acceptance.get("overridden") is True:
            errors.append("validation report used a coverage-profile downgrade")
        recorded = acceptance.get("fingerprint")
        current = dataset_fingerprint(data_root)
        if recorded != current:
            errors.append(
                "validation report is stale: dataset manifest hashes changed "
                "since validation"
            )
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(errors))


def _protocol_hashes(data_root: Path, ckpt_dir: Path) -> dict:
    hashes = {}
    for split in ("train", "val", "test"):
        path = data_root / "splits" / f"{split}.json"
        hashes[f"split_{split}"] = (
            _sha256_file(path) if path.exists() else None
        )
    for name in (
        "model.py",
        "dataset.py",
        "train.py",
        "recording.py",
        "reporting.py",
        "collection/validation.py",
    ):
        path = Path(__file__).resolve().parent / name
        hashes[f"source_{name}"] = _sha256_file(path) if path.exists() else None
    hashes["checkpoint_dir"] = str(ckpt_dir)
    return hashes


def freeze_source_snapshot(output: Path) -> dict:
    """Copy the source that defines training into the run directory.

    Hash-only provenance cannot reproduce a run after the working tree changes.
    The snapshot is small and makes the recorded hashes independently checkable.
    """
    source_files = (
        "model.py",
        "dataset.py",
        "train.py",
        "recording.py",
        "reporting.py",
        "collection/validation.py",
    )
    snapshot_dir = output / "source_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in source_files:
        source = Path(__file__).resolve().parent / name
        if not source.exists():
            continue
        destination = snapshot_dir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        manifest[f"source_{name}"] = {
            "sha256": _sha256_file(destination),
            "path": str(destination),
        }
    manifest_path = snapshot_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(dataset, args, device, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=shuffle and len(dataset) > args.batch_size,
        persistent_workers=args.num_workers > 0,
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        "spatial": batch["spatial"].to(device, non_blocking=True),
        "actions": batch["actions"].to(device, non_blocking=True),
        "action_mask": batch["action_mask"].to(device, non_blocking=True),
        "n_commands": batch["n_commands"].to(device, non_blocking=True),
        "dt": batch["dt"].to(device, non_blocking=True),
        "scalars": batch["scalars"].to(device, non_blocking=True),
        "entities": batch["entities"].to(device, non_blocking=True),
        "entity_mask": batch["entity_mask"].to(device, non_blocking=True),
        "derived": batch["derived"].to(device, non_blocking=True),
        "dones": batch["dones"].to(device, non_blocking=True),
        "rewards": batch["rewards"].to(device, non_blocking=True),
    }


def apply_action_ablation(batch: dict, zero_actions: bool) -> dict:
    """Return a batch with command features removed for the no-action control."""
    if not zero_actions:
        return batch
    batch = dict(batch)
    batch["actions"] = torch.zeros_like(batch["actions"])
    batch["action_mask"] = torch.zeros_like(batch["action_mask"])
    batch["n_commands"] = torch.zeros_like(batch["n_commands"])
    return batch


def forward_loss(
    model: JEPA,
    batch: dict,
    args,
    *,
    open_loop: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch = apply_action_ablation(batch, args.zero_actions)
    (
        predictions,
        targets,
        _,
        z_all,
        aux_predictions,
        aux_targets,
        direct_predictions,
        direct_targets,
    ) = model(
        batch["spatial"],
        batch["actions"],
        batch["action_mask"],
        batch["dt"],
        batch["n_commands"],
        batch["scalars"],
        batch["entities"],
        batch["entity_mask"],
        batch["derived"],
        return_all_states=True,
        return_aux=True,
        return_direct=True,
        open_loop=open_loop,
        structured_noise=args.structured_noise,
    )
    latent_loss, parts = vicreg_loss(
        predictions,
        targets,
        representations=z_all,
        var_weight=args.var_weight,
        cov_weight=args.cov_weight,
    )
    aux_loss = F.mse_loss(aux_predictions, aux_targets)
    structured = torch.cat([batch["scalars"], batch["derived"]], dim=-1)
    if open_loop:
        previous = torch.cat([structured[:, :1], aux_predictions[:, :-1]], dim=1)
    else:
        previous = structured[:, :-1]
    delta = aux_predictions - previous
    delta_penalty = delta.pow(2).mean()
    gate_penalty = (
        torch.sigmoid(model.aux_gate).mean()
        if model.use_aux_gate
        else torch.zeros((), device=aux_predictions.device)
    )
    direct_loss = F.mse_loss(direct_predictions, direct_targets)
    parts["aux"] = float(aux_loss.detach())
    parts["delta"] = float(delta_penalty.detach())
    parts["gate"] = float(gate_penalty.detach())
    parts["direct"] = float(direct_loss.detach())
    return (
        latent_loss
        + args.aux_weight * aux_loss
        + args.delta_weight * delta_penalty
        + args.gate_weight * gate_penalty
        + args.direct_weight * direct_loss,
        parts,
    )


def train_epoch(model, loader, optimizer, scheduler, device, args, epoch: int, step_offset: int) -> tuple[dict, int]:
    model.train()
    totals = {
        "loss": 0.0,
        "invariance": 0.0,
        "variance": 0.0,
        "covariance": 0.0,
        "aux": 0.0,
        "delta": 0.0,
        "gate": 0.0,
        "direct": 0.0,
    }
    count = 0
    step = step_offset
    start = time.time()
    use_amp = args.amp and device.type == "cuda"

    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        open_loop = (
            args.open_loop_prob > 0
            and float(torch.rand(1, device=device).item()) < args.open_loop_prob
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, parts = forward_loss(model, batch, args, open_loop=open_loop)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if args.target_mode == "online":
            model.update_target(0.0)
        else:
            ema_total = getattr(args, "ema_total_steps", args.epochs * len(loader))
            momentum = args.ema + (0.999 - args.ema) * min(1.0, step / max(1, ema_total))
            model.update_target(momentum)

        step += 1
        count += 1
        for key in totals:
            totals[key] += parts[key] if key != "loss" else float(loss.detach())
        if step % 50 == 0:
            avg = {k: v / max(1, count) for k, v in totals.items()}
            print(
                f"  epoch {epoch:03d} step {step:06d} | loss {avg['loss']:.4f} "
                f"inv {avg['invariance']:.4f} var {avg['variance']:.4f} "
                f"cov {avg['covariance']:.4f} aux {avg['aux']:.4f} "
                f"delta {avg['delta']:.4f} gate {avg['gate']:.4f} "
                f"direct {avg['direct']:.4f} | {time.time() - start:.0f}s",
                flush=True,
            )
        if args.max_steps and step >= args.max_steps:
            break
        if args.overfit_one_batch and count >= 200:
            break

    return {k: v / max(1, count) for k, v in totals.items()}, step


@torch.no_grad()
def validate(model, loader, device, args) -> dict:
    model.eval()
    totals = {
        "loss": 0.0,
        "invariance": 0.0,
        "variance": 0.0,
        "covariance": 0.0,
        "aux": 0.0,
        "delta": 0.0,
        "gate": 0.0,
        "direct": 0.0,
    }
    count = 0
    use_amp = args.amp and device.type == "cuda"
    for batch in loader:
        batch = move_batch(batch, device)
        n = batch["spatial"].shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, parts = forward_loss(model, batch, args)
        for key in totals:
            value = parts[key] if key != "loss" else float(loss)
            totals[key] += value * n
        count += n
    return {k: v / max(1, count) for k, v in totals.items()}


@torch.no_grad()
def collect_probe_features(model, loader, device, max_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    features, targets = [], []
    collected = 0
    for batch in loader:
        spatial = batch["spatial"].to(device)
        scalars = batch["scalars"].to(device)
        b, k1 = spatial.shape[:2]
        z = model.encoder(spatial.flatten(0, 1)).view(b, k1, -1)
        features.append(z.reshape(-1, z.shape[-1]).float())
        targets.append(scalars.reshape(-1, scalars.shape[-1]).float())
        collected += z.shape[0] * z.shape[1]
        if collected >= max_samples:
            break
    if not features:
        return torch.zeros(0, model.encoder.net[-1].out_features), torch.zeros(0, len(SCALAR_KEYS))
    return torch.cat(features, dim=0).cpu(), torch.cat(targets, dim=0).cpu()


def ridge_fit(x: torch.Tensor, y: torch.Tensor, ridge: float) -> torch.Tensor:
    x = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)
    xtx = x.t() @ x
    reg = ridge * torch.eye(xtx.shape[0])
    return torch.linalg.solve(xtx + reg, x.t() @ y)


def probe_metrics(x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> dict:
    x_aug = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)
    pred = x_aug @ weights
    ss_res = ((y - pred) ** 2).sum(dim=0)
    ss_tot = ((y - y.mean(dim=0)) ** 2).sum(dim=0)
    mae = (y - pred).abs().mean(dim=0)
    constant = y.std(dim=0) < 1e-6
    r2 = torch.where(
        constant,
        torch.full_like(ss_tot, float("nan")),
        1.0 - ss_res / ss_tot.clamp(min=1e-8),
    )
    return {
        key: {
            "r2": None if bool(constant[i]) else float(r2[i]),
            "mae": float(mae[i]),
        }
        for i, key in enumerate(SCALAR_KEYS)
    }


def make_probe_loader(dataset, args, device) -> DataLoader:
    indices = probe_indices(dataset, args.probe_samples)
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=min(args.batch_size, 32),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )


@torch.no_grad()
def fit_probe(model, train_ds, val_ds, test_ds, device, args) -> dict:
    """Fit on balanced train features and report independently on val/test."""
    model.eval()
    train_loader = make_probe_loader(train_ds, args, device)
    x_train, y_train = collect_probe_features(model, train_loader, device, args.probe_samples)
    if x_train.numel() == 0:
        return {}
    weights = ridge_fit(x_train, y_train, args.probe_ridge)
    report = {
        "fit_split": "train",
        "fit_samples": int(x_train.shape[0]),
        "train": probe_metrics(x_train, y_train, weights),
    }
    if val_ds is not None:
        x_eval, y_eval = collect_probe_features(
            model, make_probe_loader(val_ds, args, device), device, args.probe_samples
        )
        report["eval_samples"] = int(x_eval.shape[0])
        report["val"] = probe_metrics(x_eval, y_eval, weights)
    if test_ds is not None:
        x_test, y_test = collect_probe_features(
            model, make_probe_loader(test_ds, args, device), device, args.probe_samples
        )
        report["test_samples"] = int(x_test.shape[0])
        report["test"] = probe_metrics(x_test, y_test, weights)

    print("\nLinear probe (frozen spatial encoder; balanced across episodes):")
    for key in SCALAR_KEYS:
        parts = []
        for split in ("train", "val", "test"):
            if split not in report:
                continue
            value = report[split][key]["r2"]
            shown = "n/a" if value is None else f"{value: .3f}"
            parts.append(f"{split} R2 {shown}")
        print(f"  {key:24s} " + " | ".join(parts))
    return report

@torch.no_grad()
def representation_diagnostics(model, loader, device, args) -> dict:
    """Evaluate latent and structured prediction against fair baselines.

    Two structured protocols are reported separately:

    * teacher-forced: each step receives the real current latent and the real
      current structured state; this measures one-step conditional prediction;
    * open-loop: each step receives the model's own previous latent and its own
      previous structured prediction; future observations are not used.

    The open-loop protocol is the one that matters for planning. All baselines
    use the same targets, normalization and prediction horizon.
    """
    model.eval()
    k = args.seq_len
    shuffle_generator = torch.Generator(device=device).manual_seed(0)
    totals = {
        "model": 0.0,
        "zero_actions": 0.0,
        "shuffled_actions": 0.0,
        "persistence": 0.0,
        "target_temporal_change": 0.0,
        "online_target_same_state": 0.0,
        "aux_teacher": 0.0,
        "aux_open_loop": 0.0,
        "aux_teacher_zero": 0.0,
        "aux_open_loop_zero": 0.0,
        "aux_teacher_shuffled": 0.0,
        "direct": 0.0,
        "direct_zero": 0.0,
        "structured_persistence": 0.0,
        "structured_initial_persistence": 0.0,
    }
    horizon_keys = (
        "aux_teacher",
        "aux_open_loop",
        "aux_teacher_zero",
        "aux_open_loop_zero",
        "direct",
        "direct_zero",
        "structured_persistence",
        "structured_initial_persistence",
    )
    horizons = {key: torch.zeros(k, dtype=torch.float64) for key in horizon_keys}
    count = 0

    def per_horizon(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            F.mse_loss(prediction, target, reduction="none")
            .mean(dim=0)
            .mean(dim=-1)
            .double()
            .cpu()
        )

    for batch in loader:
        batch = move_batch(batch, device)
        batch = apply_action_ablation(batch, args.zero_actions)

        z_target_all = model.encode_state(
            batch["spatial"].flatten(0, 1),
            batch["scalars"].flatten(0, 1),
            batch["entities"].flatten(0, 1),
            batch["entity_mask"].flatten(0, 1),
            batch["derived"].flatten(0, 1),
            target=True,
        ).view(batch["spatial"].shape[0], batch["spatial"].shape[1], -1)
        targets = z_target_all[:, 1:]
        structured = torch.cat([batch["scalars"], batch["derived"]], dim=-1)
        structured_targets = structured[:, 1:]

        predictions, _, z_online0, aux_teacher, aux_targets, direct, _ = model(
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
            return_direct=True,
            open_loop=False,
        )
        _, _, _, aux_open_loop, _ = model(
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
            open_loop=True,
        )

        zero_batch = apply_action_ablation(batch, True)
        (
            zero_predictions,
            _,
            _,
            zero_aux_teacher,
            _,
            direct_zero,
            _,
        ) = model(
            zero_batch["spatial"],
            zero_batch["actions"],
            zero_batch["action_mask"],
            zero_batch["dt"],
            zero_batch["n_commands"],
            zero_batch["scalars"],
            zero_batch["entities"],
            zero_batch["entity_mask"],
            zero_batch["derived"],
            return_aux=True,
            return_direct=True,
            open_loop=False,
        )
        _, _, _, zero_aux_open_loop, _ = model(
            zero_batch["spatial"],
            zero_batch["actions"],
            zero_batch["action_mask"],
            zero_batch["dt"],
            zero_batch["n_commands"],
            zero_batch["scalars"],
            zero_batch["entities"],
            zero_batch["entity_mask"],
            zero_batch["derived"],
            return_aux=True,
            open_loop=True,
        )

        perm = torch.randperm(
            batch["spatial"].shape[0],
            device=device,
            generator=shuffle_generator,
        )
        shuffled_predictions, _, _, shuffled_aux, _ = model(
            batch["spatial"],
            batch["actions"][perm],
            batch["action_mask"][perm],
            batch["dt"],
            batch["n_commands"][perm],
            batch["scalars"],
            batch["entities"],
            batch["entity_mask"],
            batch["derived"],
            return_aux=True,
            open_loop=False,
        )

        n = batch["spatial"].shape[0]
        persistence = F.mse_loss(z_target_all[:, :1].expand_as(targets), targets)
        totals["model"] += float(F.mse_loss(predictions, targets)) * n
        totals["zero_actions"] += float(F.mse_loss(zero_predictions, targets)) * n
        totals["shuffled_actions"] += (
            float(F.mse_loss(shuffled_predictions, targets)) * n
        )
        totals["persistence"] += float(persistence) * n
        totals["target_temporal_change"] += (
            float(F.mse_loss(z_target_all[:, :-1], z_target_all[:, 1:])) * n
        )
        totals["online_target_same_state"] += (
            float(F.mse_loss(z_online0, z_target_all[:, 0])) * n
        )

        totals["aux_teacher"] += (
            float(F.mse_loss(aux_teacher, aux_targets)) * n
        )
        totals["aux_open_loop"] += (
            float(F.mse_loss(aux_open_loop, aux_targets)) * n
        )
        totals["aux_teacher_zero"] += (
            float(F.mse_loss(zero_aux_teacher, aux_targets)) * n
        )
        totals["aux_open_loop_zero"] += (
            float(F.mse_loss(zero_aux_open_loop, aux_targets)) * n
        )
        totals["aux_teacher_shuffled"] += (
            float(F.mse_loss(shuffled_aux, aux_targets)) * n
        )
        totals["direct"] += float(F.mse_loss(direct, aux_targets)) * n
        totals["direct_zero"] += float(F.mse_loss(direct_zero, aux_targets)) * n

        structured_persistence = F.mse_loss(
            structured[:, :-1], structured_targets
        )
        structured_initial = F.mse_loss(
            structured[:, :1].expand_as(structured_targets), structured_targets
        )
        totals["structured_persistence"] += float(structured_persistence) * n
        totals["structured_initial_persistence"] += (
            float(structured_initial) * n
        )

        horizons["aux_teacher"] += per_horizon(aux_teacher, aux_targets) * n
        horizons["aux_open_loop"] += per_horizon(aux_open_loop, aux_targets) * n
        horizons["aux_teacher_zero"] += (
            per_horizon(zero_aux_teacher, aux_targets) * n
        )
        horizons["aux_open_loop_zero"] += (
            per_horizon(zero_aux_open_loop, aux_targets) * n
        )
        horizons["direct"] += per_horizon(direct, aux_targets) * n
        horizons["direct_zero"] += per_horizon(direct_zero, aux_targets) * n
        horizons["structured_persistence"] += (
            per_horizon(structured[:, :-1], structured_targets) * n
        )
        horizons["structured_initial_persistence"] += (
            per_horizon(
                structured[:, :1].expand_as(structured_targets),
                structured_targets,
            )
            * n
        )
        count += n

    result = {key: value / max(1, count) for key, value in totals.items()}
    result["horizons"] = {
        key: (value / max(1, count)).tolist() for key, value in horizons.items()
    }
    result["action_gain_vs_zero"] = (
        (result["zero_actions"] - result["model"]) / max(result["zero_actions"], 1e-12)
    )
    result["action_gain_vs_persistence"] = (
        (result["persistence"] - result["model"]) / max(result["persistence"], 1e-12)
    )
    result["aux_teacher_gain_vs_zero"] = (
        (result["aux_teacher_zero"] - result["aux_teacher"])
        / max(result["aux_teacher_zero"], 1e-12)
    )
    result["aux_open_loop_gain_vs_zero"] = (
        (result["aux_open_loop_zero"] - result["aux_open_loop"])
        / max(result["aux_open_loop_zero"], 1e-12)
    )
    result["aux_teacher_over_persistence"] = (
        result["aux_teacher"] / max(result["structured_persistence"], 1e-12)
    )
    result["aux_open_loop_over_persistence"] = (
        result["aux_open_loop"] / max(result["structured_persistence"], 1e-12)
    )
    result["aux_open_loop_over_initial"] = (
        result["aux_open_loop"] / max(result["structured_initial_persistence"], 1e-12)
    )
    result["direct_over_initial"] = (
        result["direct"] / max(result["structured_initial_persistence"], 1e-12)
    )
    result["direct_gain_vs_zero"] = (
        (result["direct_zero"] - result["direct"])
        / max(result["direct_zero"], 1e-12)
    )
    result["aux_open_loop_gain_vs_initial"] = 1.0 - (
        result["aux_open_loop"]
        / max(result["structured_initial_persistence"], 1e-12)
    )
    result["direct_gain_vs_initial"] = 1.0 - (
        result["direct"]
        / max(result["structured_initial_persistence"], 1e-12)
    )
    result["open_loop_valid"] = (
        getattr(args, "action_context_mode", "teacher") != "teacher"
    )

    print(
        "\nDynamics diagnostics (same target encoder, same horizon): "
        f"persistence={result['persistence']:.6f} | "
        f"model={result['model']:.6f} | "
        f"zero_actions={result['zero_actions']:.6f} | "
        f"shuffled_actions={result['shuffled_actions']:.6f}"
    )
    print(
        f"  action gain vs zero: {result['action_gain_vs_zero']:+.3%} | "
        f"vs persistence: {result['action_gain_vs_persistence']:+.3%} | "
        f"temporal target change: {result['target_temporal_change']:.6f} | "
        f"online/EMA same-state gap: {result['online_target_same_state']:.6f}"
    )
    print(
        "  structured teacher-forced: "
        f"model={result['aux_teacher']:.5f} | "
        f"persistence={result['structured_persistence']:.5f} | "
        f"ratio={result['aux_teacher_over_persistence']:.3f} | "
        f"gain vs no action {result['aux_teacher_gain_vs_zero']:+.2%}"
    )
    print(
        "  structured open-loop:     "
        f"model={result['aux_open_loop']:.5f} | "
        f"initial persistence={result['structured_initial_persistence']:.5f} | "
        f"gain vs initial={result['aux_open_loop_gain_vs_initial']:+.2%} | "
        f"ratio={result['aux_open_loop_over_initial']:.3f} | "
        f"gain vs no action {result['aux_open_loop_gain_vs_zero']:+.2%}"
    )
    print(
        "  direct multi-horizon:     "
        f"model={result['direct']:.5f} | "
        f"initial persistence={result['structured_initial_persistence']:.5f} | "
        f"ratio={result['direct_over_initial']:.3f} | "
        f"gain vs no action {result['direct_gain_vs_zero']:+.2%}"
    )
    print(
        "  open-loop MSE by horizon: "
        + " ".join(f"{value:.5f}" for value in result["horizons"]["aux_open_loop"])
        + " | persistence: "
        + " ".join(
            f"{value:.5f}"
            for value in result["horizons"]["structured_persistence"]
        )
    )
    return result


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.action_context_mode == "teacher":
        if args.open_loop_prob > 0:
            raise SystemExit(
                "teacher action grounding leaks future state into later "
                "commands; set --open-loop-prob 0 or use initial/none"
            )
        if args.direct_weight > 0:
            raise SystemExit(
                "teacher action grounding is invalid for the direct "
                "multi-horizon objective; use initial/none"
            )
        print(
            "WARNING: teacher action grounding selected. Only one-step "
            "conditional metrics are valid; open-loop diagnostics are marked "
            "invalid."
        )

    device = resolve_device(args.device)
    data_root = Path(args.data).expanduser().resolve()
    data_errors = _data_validation_errors(data_root)
    if data_errors:
        if not args.allow_data_errors:
            raise SystemExit(
                "Refusing to train on a dataset with validation errors:\n  - "
                + "\n  - ".join(data_errors)
                + "\nRun scripts/validate_jepa_dataset.py or pass "
                "--allow-data-errors for diagnostics only."
            )
        print(
            "WARNING: training despite dataset validation errors "
            f"({len(data_errors)}); results are diagnostic only."
        )

    output = Path(args.output).expanduser()
    existing = [
        name
        for name in ("last.pt", "best.pt", "metrics.jsonl")
        if (output / name).exists()
    ]
    if existing and not args.overwrite:
        raise SystemExit(
            f"Output directory {output} already contains {existing}; "
            "use a new directory or pass --overwrite"
        )
    output.mkdir(parents=True, exist_ok=True)
    if args.overwrite and (output / "metrics.jsonl").exists():
        # Validation has already passed. Preserve the previous metrics instead
        # of deleting history when a run is intentionally restarted.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = output / f"metrics.overwrite-{stamp}.jsonl"
        (output / "metrics.jsonl").replace(backup)
        print(f"Preserved previous metrics at {backup}")

    print(f"Device: {device}")
    print(f"Data:   {Path(args.data).expanduser()}")

    train_ds = JEPATrajectoryDataset(
        args.data,
        seq_len=args.seq_len,
        image_size=args.image_size,
        split="train",
        val_fraction=args.val_fraction,
        seed=args.seed,
        frame_stride=args.frame_stride,
        visibility_mode=args.visibility_mode,
        require_commands=args.require_commands,
        min_command_transitions=args.min_command_transitions,
        action_context_mode=args.action_context_mode,
    )
    val_ds = JEPATrajectoryDataset(
        args.data,
        seq_len=args.seq_len,
        image_size=args.image_size,
        split="val",
        val_fraction=args.val_fraction,
        seed=args.seed,
        frame_stride=args.frame_stride,
        visibility_mode=args.visibility_mode,
        require_commands=args.require_commands,
        min_command_transitions=args.min_command_transitions,
        action_context_mode=args.action_context_mode,
    )
    has_val = len(val_ds) > 0
    if not has_val:
        print("WARNING: no validation episodes; using the training split for validation.")
        val_ds = train_ds

    try:
        test_ds = JEPATrajectoryDataset(
            args.data,
            seq_len=args.seq_len,
            image_size=args.image_size,
            split="test",
            val_fraction=args.val_fraction,
            seed=args.seed,
            frame_stride=args.frame_stride,
            visibility_mode=args.visibility_mode,
            require_commands=args.require_commands,
            min_command_transitions=args.min_command_transitions,
            action_context_mode=args.action_context_mode,
        )
        has_test = len(test_ds) > 0
    except Exception as exc:
        print(f"WARNING: test split unavailable: {type(exc).__name__}: {exc}")
        test_ds = None
        has_test = False

    # The probe measures representation quality, not action coverage. Sampling
    # it from command-containing sequences biases it toward the opening phase
    # of each game, so build separate datasets without that filter.
    probe_datasets: dict[str, JEPATrajectoryDataset | None] = {}
    if not args.no_probe:
        for split, source in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
            if source is None:
                probe_datasets[split] = None
                continue
            try:
                probe_datasets[split] = JEPATrajectoryDataset(
                    args.data,
                    seq_len=args.seq_len,
                    image_size=args.image_size,
                    split=split,
                    val_fraction=args.val_fraction,
                    seed=args.seed,
                    frame_stride=args.frame_stride,
                    visibility_mode=args.visibility_mode,
                    require_commands=False,
                    action_context_mode=args.action_context_mode,
                )
            except Exception as exc:
                print(
                    f"WARNING: probe {split} dataset unavailable: "
                    f"{type(exc).__name__}: {exc}"
                )
                probe_datasets[split] = source

    sample = train_ds.scalar_sample(
        max_frames=20000, seed=args.normalization_seed
    )
    scalar_mean = sample.mean(axis=0)
    scalar_std = sample.std(axis=0)
    scalar_std[scalar_std < 1e-3] = 1.0

    derived_sample = train_ds.structured_sample(
        max_states=20000, seed=args.normalization_seed
    )
    if derived_sample.size:
        derived_mean = derived_sample.mean(axis=0)
        derived_std = derived_sample.std(axis=0)
    else:
        derived_mean = np.zeros(derived_sample.shape[1], dtype=np.float32)
        derived_std = np.ones(derived_sample.shape[1], dtype=np.float32)
    derived_std[derived_std < 1e-3] = 1.0
    for dataset in (
        train_ds,
        val_ds,
        test_ds,
        *probe_datasets.values(),
    ):
        if dataset is not None:
            dataset.scalar_mean = scalar_mean
            dataset.scalar_std = scalar_std
            dataset.derived_mean = derived_mean
            dataset.derived_std = derived_std

    normalization_sha256 = {
        name: hashlib.sha256(
            np.asarray(value, dtype=np.float32).tobytes()
        ).hexdigest()
        for name, value in (
            ("scalar_mean", scalar_mean),
            ("scalar_std", scalar_std),
            ("derived_mean", derived_mean),
            ("derived_std", derived_std),
        )
    }
    source_snapshot = freeze_source_snapshot(output)
    run_meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "args": vars(args),
        "data_root": str(data_root),
        "device": str(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "git": _git_state(Path(__file__).resolve().parents[2]),
        "protocol_hashes": _protocol_hashes(data_root, output),
        "source_snapshot": source_snapshot,
        "normalization_sha256": normalization_sha256,
    }
    with open(output / "run_meta.json", "w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, indent=2)

    print(
        f"Episodes: {len(train_ds.episodes)} train / "
        f"{len(val_ds.episodes)} val / "
        f"{len(test_ds.episodes) if test_ds is not None else 0} test"
    )
    print(
        f"Sequences: {len(train_ds)} train / {len(val_ds)} val / "
        f"{len(test_ds) if test_ds is not None else 0} test"
    )
    if args.zero_actions:
        print("Action ablation: command features are zeroed for both training and evaluation.")
    print(
        f"Action context: {args.action_context_mode} | "
        f"open-loop training probability: {args.open_loop_prob:.2f}"
    )

    train_loader = make_loader(train_ds, args, device, shuffle=True)
    val_loader = make_loader(val_ds, args, device, shuffle=False)

    model = JEPA(
        embed_dim=args.embed_dim,
        width=args.width,
        aux_use_latent=args.aux_use_latent,
        use_aux_gate=args.aux_gate,
    ).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * max(1, len(train_loader)))
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = min(args.warmup_steps, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    args.ema_total_steps = total_steps

    metrics_path = output / "metrics.jsonl"
    best_val = float("inf")
    step = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics, step = train_epoch(
            model, train_loader, optimizer, scheduler, device, args, epoch, step
        )
        val_metrics = validate(model, val_loader, device, args)
        record = {
            "epoch": epoch,
            "step": step,
            "lr": scheduler.get_last_lr()[0],
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"epoch {epoch:03d} | train loss {train_metrics['loss']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} | val inv {val_metrics['invariance']:.4f} "
            f"| val aux {val_metrics['aux']:.4f}",
            flush=True,
        )

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "scalar_mean": scalar_mean.tolist(),
            "scalar_std": scalar_std.tolist(),
            "derived_mean": derived_mean.tolist(),
            "derived_std": derived_std.tolist(),
            "data_root": str(data_root),
            "run_meta": run_meta,
        }
        torch.save(checkpoint, output / "last.pt")
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(checkpoint, output / "best.pt")

        if args.max_steps and step >= args.max_steps:
            print(f"Reached --max-steps={args.max_steps}; stopping early.")
            break

    test_loader = make_loader(test_ds, args, device, shuffle=False) if has_test else None
    if not args.no_probe:
        probe = fit_probe(
            model,
            probe_datasets.get("train") or train_ds,
            probe_datasets.get("val") if has_val else None,
            probe_datasets.get("test") if has_test else None,
            device,
            args,
        )
        with open(output / "probe.json", "w", encoding="utf-8") as f:
            json.dump(probe, f, indent=2)

    if not args.no_diagnostics:
        diagnostics = representation_diagnostics(model, val_loader, device, args)
        with open(output / "diagnostics.json", "w", encoding="utf-8") as f:
            json.dump(diagnostics, f, indent=2)

    print(f"\nSaved checkpoints and metrics to {output}")


if __name__ == "__main__":
    main()
