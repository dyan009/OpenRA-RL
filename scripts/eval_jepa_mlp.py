#!/usr/bin/env python3
"""Nonlinear MLP baseline for structured next-state prediction.

This is an independent check on whether a learned JEPA adds value beyond a
simple ``state + action + dt`` model. For each horizon it trains two MLPs:

* state + dt;
* state + action summaries + dt.

Both predict the delta from the current state, so zero delta is persistence.
The action effect is the error reduction of the second model over the first.
Early stopping uses the validation split; the test split is evaluated once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_jepa_baseline import (
    collect,
    data_signature,
    environment_signature,
    load_checkpoint,
    make_dataset,
    normalization_signature,
    script_signature,
)


class DeltaMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden: int = 256,
        layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        modules: list[nn.Module] = []
        current = input_dim
        for _ in range(max(1, layers)):
            modules.extend(
                [
                    nn.Linear(current, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            current = hidden
        modules.append(nn.Linear(current, output_dim))
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    seed: int,
) -> tuple[DeltaMLP, dict]:
    torch.manual_seed(seed)
    model = DeltaMLP(
        x_train.shape[1],
        y_train.shape[1],
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best_state = None
    best_val = float("inf")
    best_epoch = 0
    patience = 0
    generator = torch.Generator().manual_seed(seed)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(x_train.shape[0], generator=generator)
        for start in range(0, len(order), args.batch_size):
            index = order[start : start + args.batch_size]
            prediction = model(x_train[index])
            loss = F.mse_loss(prediction, y_train[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(F.mse_loss(model(x_val), y_val))
        if val_loss < best_val - 1e-9:
            best_val = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "best_epoch": best_epoch,
        "best_val_delta_mse": best_val,
        "epochs_run": epoch,
    }


@torch.no_grad()
def predict(
    model: DeltaMLP, x: torch.Tensor, state: torch.Tensor
) -> torch.Tensor:
    return state + model(x)


def metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    state: torch.Tensor,
    flags: torch.Tensor,
    episodes: list[str],
) -> dict:
    mse = (prediction - target).pow(2).mean()
    persistence = (state - target).pow(2).mean()
    per_sample = (prediction - target).pow(2).mean(dim=1)
    result = {
        "model": float(mse),
        "persistence": float(persistence),
        "ratio": float(mse / max(persistence, 1e-12)),
    }
    for index, name in enumerate(("move", "combat", "economy")):
        selected = flags[:, index] > 0.5
        if not selected.any():
            continue
        result[f"{name}_model"] = float(
            (prediction[selected] - target[selected]).pow(2).mean()
        )
        result[f"{name}_persistence"] = float(
            (state[selected] - target[selected]).pow(2).mean()
        )
        result[f"{name}_samples"] = int(selected.sum())
    by_episode: dict[str, list[int]] = {}
    for index, episode in enumerate(episodes):
        by_episode.setdefault(str(episode), []).append(index)
    episode_rows = []
    for episode, indices in sorted(by_episode.items()):
        episode_index = torch.tensor(indices, dtype=torch.long)
        episode_rows.append(
            {
                "episode": episode,
                "samples": len(indices),
                "model": float(per_sample[episode_index].mean()),
                "persistence": float(
                    (state[episode_index] - target[episode_index])
                    .pow(2)
                    .mean()
                ),
            }
        )
    if episode_rows:
        result["per_episode"] = episode_rows
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="MLP baseline for JEPA data")
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True, help="Checkpoint for normalization")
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
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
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
    val = data["val"]
    if train["state"].shape[0] == 0 or val["state"].shape[0] == 0:
        raise RuntimeError("Train and val splits are required")
    k = train["targets"].shape[1]
    min_commands = (
        args.min_command_transitions
        if args.min_command_transitions is not None
        else ckpt["args"].get("min_command_transitions", 0)
    )
    report = {
        "protocol": {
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
            "device": str(device),
            "model": "mlp",
            "hidden": args.hidden,
            "layers": args.layers,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "seed": args.seed,
        },
        "splits": {},
    }

    for horizon in range(1, k + 1):
        state_train = train["state"].to(device)
        target_train = train["targets"][:, horizon - 1].to(device)
        delta_train = target_train - state_train
        dt_train = train["actions"][:, :horizon, -1].to(device)
        action_train = train["actions"][:, :horizon].flatten(1).to(device)

        state_val = val["state"].to(device)
        target_val = val["targets"][:, horizon - 1].to(device)
        delta_val = target_val - state_val
        dt_val = val["actions"][:, :horizon, -1].to(device)
        action_val = val["actions"][:, :horizon].flatten(1).to(device)

        state_model, state_info = train_mlp(
            torch.cat([state_train, dt_train], dim=1),
            delta_train,
            torch.cat([state_val, dt_val], dim=1),
            delta_val,
            device,
            args,
            args.seed + horizon,
        )
        action_model, action_info = train_mlp(
            torch.cat([state_train, action_train], dim=1),
            delta_train,
            torch.cat([state_val, action_val], dim=1),
            delta_val,
            device,
            args,
            args.seed + 100 + horizon,
        )

        for split in splits:
            if split == "train":
                continue
            split_data = data[split]
            if split_data["state"].shape[0] == 0:
                continue
            state_eval = split_data["state"].to(device)
            target_eval = split_data["targets"][:, horizon - 1].to(device)
            dt_eval = split_data["actions"][:, :horizon, -1].to(device)
            action_eval = split_data["actions"][:, :horizon].flatten(1).to(device)
            state_prediction = predict(
                state_model, torch.cat([state_eval, dt_eval], dim=1), state_eval
            )
            action_prediction = predict(
                action_model,
                torch.cat([state_eval, action_eval], dim=1),
                state_eval,
            )
            state_metrics = metrics(
                state_prediction,
                target_eval,
                state_eval,
                split_data["flags"],
                split_data["episodes"],
            )
            action_metrics = metrics(
                action_prediction,
                target_eval,
                state_eval,
                split_data["flags"],
                split_data["episodes"],
            )
            entry = {
                "state_dt": state_metrics,
                "state_action_dt": action_metrics,
                "action_gain_dt_matched": (
                    state_metrics["model"] - action_metrics["model"]
                )
                / max(state_metrics["model"], 1e-12),
                "training": {
                    "state_dt": state_info,
                    "state_action_dt": action_info,
                },
            }
            if "per_episode" in state_metrics and "per_episode" in action_metrics:
                state_rows = {
                    row["episode"]: row for row in state_metrics["per_episode"]
                }
                gains = []
                for row in action_metrics["per_episode"]:
                    baseline = state_rows.get(row["episode"])
                    if baseline is None:
                        continue
                    gains.append(
                        (baseline["model"] - row["model"])
                        / max(baseline["model"], 1e-12)
                    )
                if gains:
                    entry["episode_action_gain_mean"] = float(np.mean(gains))
                    entry["episode_action_gain_std"] = float(np.std(gains))
                    entry["episode_action_gain_positive"] = int(
                        sum(gain > 0 for gain in gains)
                    )
                    entry["episode_action_gain_n"] = len(gains)
            report["splits"].setdefault(split, {})[f"h{horizon}"] = entry

            print(
                f"[{split}] h{horizon}: persistence="
                f"{state_metrics['persistence']:.5f} "
                f"state+dt={state_metrics['model']:.5f} "
                f"(ratio {state_metrics['ratio']:.3f}) "
                f"state+action+dt={action_metrics['model']:.5f} "
                f"(ratio {action_metrics['ratio']:.3f}) "
                f"action gain={entry['action_gain_dt_matched']:+.2%} "
                f"episode mean="
                f"{entry.get('episode_action_gain_mean', 0):+.2%} "
                f"positive="
                f"{entry.get('episode_action_gain_positive', 0)}"
                f"/{entry.get('episode_action_gain_n', 0)}"
            )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
