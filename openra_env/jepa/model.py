"""Small action-conditioned JEPA for OpenRA observations.

The encoder maps a 9-channel spatial tensor to a latent vector. A predictor
maps ``(z_t, action_t)`` to ``z_{t+1}`` in latent space; an EMA target encoder
provides the regression targets. No pixel decoder is used.

Actions are variable-length command sets, so they are encoded with a
DeepSets-style mean/max pool over per-command features plus the number of
game ticks the transition covers.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from openra_env.jepa.dataset import (
    COMMAND_FEATURE_DIM,
    DERIVED_FEATURE_DIM,
    ENTITY_FEATURE_DIM,
)
from openra_env.jepa.recording import SCALAR_KEYS


class SpatialEncoder(nn.Module):
    def __init__(self, in_channels: int = 9, embed_dim: int = 256, width: int = 64):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, w, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, w),
            nn.GELU(),
            nn.Conv2d(w, w * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, w * 2),
            nn.GELU(),
            nn.Conv2d(w * 2, w * 4, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, w * 4),
            nn.GELU(),
            nn.Conv2d(w * 4, w * 8, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, w * 8),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(w * 8, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActionEncoder(nn.Module):
    def __init__(
        self,
        feature_dim: int = COMMAND_FEATURE_DIM,
        hidden_dim: int = 128,
        out_dim: int = 128,
    ):
        super().__init__()
        self.command = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        dt: torch.Tensor,
        n_commands: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # features: (B, M, F), mask: (B, M), dt: (B,)
        h = self.command(features)
        m = mask.unsqueeze(-1).to(h.dtype)
        denom = m.sum(dim=1).clamp(min=1.0)
        mean = (h * m).sum(dim=1) / denom

        has_any = mask.any(dim=1, keepdim=True)
        maxed = h.masked_fill(m == 0, -1e9).max(dim=1).values
        maxed = torch.where(has_any, maxed, torch.zeros_like(maxed))

        dt_feat = torch.log1p(dt.clamp(min=0.0)) / math.log(501.0)
        if n_commands is None:
            n_commands = mask.sum(dim=1).to(h.dtype) / float(mask.shape[1])
        return self.out(
            torch.cat([mean, maxed, dt_feat.unsqueeze(-1), n_commands.unsqueeze(-1)], dim=-1)
        )


class ScalarEncoder(nn.Module):
    def __init__(self, input_dim: int = len(SCALAR_KEYS), hidden_dim: int = 64, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EntityEncoder(nn.Module):
    """DeepSets encoder over units, buildings and production-queue rows."""

    def __init__(
        self,
        feature_dim: int = ENTITY_FEATURE_DIM,
        hidden_dim: int = 128,
        out_dim: int = 128,
    ):
        super().__init__()
        self.item = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.item(features)
        m = mask.unsqueeze(-1).to(h.dtype)
        denom = m.sum(dim=1).clamp(min=1.0)
        mean = (h * m).sum(dim=1) / denom
        has_any = mask.any(dim=1, keepdim=True)
        maxed = h.masked_fill(m == 0, -1e9).max(dim=1).values
        maxed = torch.where(has_any, maxed, torch.zeros_like(maxed))
        return self.out(torch.cat([mean, maxed], dim=-1))


class Predictor(nn.Module):
    def __init__(self, embed_dim: int = 256, action_dim: int = 128, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # Residual prediction keeps early training stable.
        return z + self.net(torch.cat([z, action], dim=-1))


class JEPA(nn.Module):
    """Action-conditioned latent dynamics model.

    ``encoder`` is the spatial encoder used by the linear probe. The latent
    state used for dynamics also includes scalars and structured entities, so
    the probe still measures spatial representation quality without leaking
    the very quantities it predicts.
    """

    def __init__(
        self,
        in_channels: int = 9,
        embed_dim: int = 256,
        width: int = 64,
        action_dim: int = 128,
        action_hidden: int = 128,
        scalar_dim: int = 64,
        entity_dim: int = 128,
        aux_use_latent: bool = True,
        use_aux_gate: bool = False,
    ):
        super().__init__()
        self.encoder = SpatialEncoder(in_channels=in_channels, embed_dim=embed_dim, width=width)
        self.scalar_encoder = ScalarEncoder(
            input_dim=len(SCALAR_KEYS) + DERIVED_FEATURE_DIM,
            hidden_dim=scalar_dim,
            out_dim=scalar_dim,
        )
        self.entity_encoder = EntityEncoder(out_dim=entity_dim)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim + scalar_dim + entity_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_scalar_encoder = copy.deepcopy(self.scalar_encoder)
        self.target_entity_encoder = copy.deepcopy(self.entity_encoder)
        self.target_fusion = copy.deepcopy(self.fusion)
        for module in (
            self.target_encoder,
            self.target_scalar_encoder,
            self.target_entity_encoder,
            self.target_fusion,
        ):
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)

        self.action_encoder = ActionEncoder(
            feature_dim=COMMAND_FEATURE_DIM,
            hidden_dim=action_hidden,
            out_dim=action_dim,
        )
        self.predictor = Predictor(embed_dim=embed_dim, action_dim=action_dim)
        self.aux_use_latent = bool(aux_use_latent)
        aux_input_dim = (
            (embed_dim if self.aux_use_latent else 0)
            + action_dim
            + len(SCALAR_KEYS)
            + DERIVED_FEATURE_DIM
        )
        self.aux_head = nn.Sequential(
            nn.Linear(aux_input_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, len(SCALAR_KEYS) + DERIVED_FEATURE_DIM),
        )
        # Per-feature gate on the predicted change. Features that are constant
        # or unpredictable can stay at persistence instead of accumulating
        # noise during a rollout.
        self.use_aux_gate = bool(use_aux_gate)
        self.aux_gate = nn.Parameter(
            torch.full((len(SCALAR_KEYS) + DERIVED_FEATURE_DIM,), -3.0)
        )
        # Direct multi-horizon head: predicts the cumulative change from the
        # initial structured state at each rollout step. It does not feed its
        # own structured output back, so it cannot compound structured errors.
        self.direct_head = nn.Sequential(
            nn.Linear(
                embed_dim
                + action_dim
                + len(SCALAR_KEYS)
                + DERIVED_FEATURE_DIM,
                embed_dim,
            ),
            nn.GELU(),
            nn.Linear(embed_dim, len(SCALAR_KEYS) + DERIVED_FEATURE_DIM),
        )
        nn.init.zeros_(self.direct_head[-1].weight)
        nn.init.zeros_(self.direct_head[-1].bias)
        # Start as an exact persistence model. The residual predictor then only
        # learns deviations that actually reduce the loss, instead of spending
        # early training undoing a random residual.
        nn.init.zeros_(self.predictor.net[-1].weight)
        nn.init.zeros_(self.predictor.net[-1].bias)
        # The structured head predicts a delta. Zero-initialising the last
        # layer makes the initial model exactly equal to persistence, which is
        # the baseline it must beat.
        nn.init.zeros_(self.aux_head[-1].weight)
        nn.init.zeros_(self.aux_head[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        for module in (
            self.target_encoder,
            self.target_scalar_encoder,
            self.target_entity_encoder,
            self.target_fusion,
        ):
            module.eval()
        return self

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        modules = (
            (self.target_encoder, self.encoder),
            (self.target_scalar_encoder, self.scalar_encoder),
            (self.target_entity_encoder, self.entity_encoder),
            (self.target_fusion, self.fusion),
        )
        for target, source in modules:
            for target_param, param in zip(target.parameters(), source.parameters()):
                target_param.data.mul_(momentum).add_(param.data, alpha=1.0 - momentum)

    def encode_state(
        self,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        derived: torch.Tensor,
        *,
        target: bool = False,
    ) -> torch.Tensor:
        spatial_encoder = self.target_encoder if target else self.encoder
        scalar_encoder = self.target_scalar_encoder if target else self.scalar_encoder
        entity_encoder = self.target_entity_encoder if target else self.entity_encoder
        fusion = self.target_fusion if target else self.fusion
        z = torch.cat(
            [
                spatial_encoder(spatial),
                scalar_encoder(torch.cat([scalars, derived], dim=-1)),
                entity_encoder(entities, entity_mask),
            ],
            dim=-1,
        )
        return fusion(z)

    @torch.no_grad()
    def open_loop_rollout(
        self,
        spatial0: torch.Tensor,
        scalars0: torch.Tensor,
        entities0: torch.Tensor,
        entity_mask0: torch.Tensor,
        derived0: torch.Tensor,
        action_features: torch.Tensor,
        action_mask: torch.Tensor,
        dt: torch.Tensor,
        n_commands: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out from one initial observation and a supplied command sequence.

        Unlike :meth:`forward`, this method never receives future observations.
        It is the API that planning and honest multi-step evaluation should use.

        Shapes:
            spatial0:        (B, C, H, W)
            scalars0:        (B, D)
            entities0:       (B, M, F)
            entity_mask0:    (B, M)
            derived0:        (B, D)
            action_features: (B, K, M, F)
            action_mask:     (B, K, M)
            dt:              (B, K)

        Returns ``(latents, structured)`` with shapes ``(B, K, E)`` and
        ``(B, K, 22 + 39)``. ``structured[:, t]`` is the prediction for the
        state after transition ``t``.
        """
        current = self.encode_state(
            spatial0, scalars0, entities0, entity_mask0, derived0
        )
        structured = torch.cat([scalars0, derived0], dim=-1)
        latents = []
        structured_predictions = []
        for step in range(action_features.shape[1]):
            action = self.action_encoder(
                action_features[:, step],
                action_mask[:, step],
                dt[:, step],
                None if n_commands is None else n_commands[:, step],
            )
            parts = [action, structured]
            if self.aux_use_latent:
                parts.insert(0, current)
            delta = self.aux_head(torch.cat(parts, dim=-1))
            if self.use_aux_gate:
                delta = delta * torch.sigmoid(self.aux_gate)
            structured = structured + delta
            current = self.predictor(current, action)
            latents.append(current)
            structured_predictions.append(structured)
        return (
            torch.stack(latents, dim=1),
            torch.stack(structured_predictions, dim=1),
        )

    def forward(
        self,
        spatial: torch.Tensor,
        action_features: torch.Tensor,
        action_mask: torch.Tensor,
        dt: torch.Tensor,
        n_commands: Optional[torch.Tensor] = None,
        scalars: Optional[torch.Tensor] = None,
        entities: Optional[torch.Tensor] = None,
        entity_mask: Optional[torch.Tensor] = None,
        derived: Optional[torch.Tensor] = None,
        return_all_states: bool = False,
        return_aux: bool = False,
        return_direct: bool = False,
        open_loop: bool = False,
        structured_noise: float = 0.0,
    ):
        # spatial: (B, K+1, C, H, W), scalars: (B, K+1, D),
        # entities: (B, K+1, M, F), entity_mask: (B, K+1, M)
        b, k1 = spatial.shape[:2]
        k = k1 - 1
        if scalars is None or entities is None or entity_mask is None or derived is None:
            raise ValueError("JEPA requires scalars, derived, entities and entity_mask")

        flat = spatial.flatten(0, 1)
        z_all = self.encode_state(
            flat,
            scalars.flatten(0, 1),
            entities.flatten(0, 1),
            entity_mask.flatten(0, 1),
            derived.flatten(0, 1),
        ).view(b, k1, -1)

        structured_all = torch.cat([scalars, derived], dim=-1)
        predictions = []
        aux_predictions = []
        direct_predictions = []
        structured_anchor = structured_all[:, 0]
        current = z_all[:, 0]
        structured_current = structured_anchor
        for step in range(k):
            if self.training and structured_noise > 0:
                structured_current = structured_current + structured_noise * torch.randn_like(
                    structured_current
                )
            action = self.action_encoder(
                action_features[:, step],
                action_mask[:, step],
                dt[:, step],
                None if n_commands is None else n_commands[:, step],
            )
            # Teacher-forced single-step prediction uses the real latent and
            # real structured state at this step. Open-loop rollout uses the
            # model's own latent and its own previous structured prediction, so
            # future observations cannot leak into the result.
            z_for_aux = current if open_loop else z_all[:, step]
            aux_parts = [action, structured_current]
            if self.aux_use_latent:
                aux_parts.insert(0, z_for_aux)
            raw_delta = self.aux_head(torch.cat(aux_parts, dim=-1))
            if self.use_aux_gate:
                delta = raw_delta * torch.sigmoid(self.aux_gate)
            else:
                delta = raw_delta
            structured_next = structured_current + delta
            aux_predictions.append(structured_next)
            current = self.predictor(current, action)
            predictions.append(current)
            if return_direct:
                direct_delta = self.direct_head(
                    torch.cat([current, action, structured_anchor], dim=-1)
                )
                direct_predictions.append(structured_anchor + direct_delta)
            structured_current = (
                structured_next if open_loop else structured_all[:, step + 1]
            )

        with torch.no_grad():
            targets = self.encode_state(
                spatial[:, 1:].flatten(0, 1),
                scalars[:, 1:].flatten(0, 1),
                entities[:, 1:].flatten(0, 1),
                entity_mask[:, 1:].flatten(0, 1),
                derived[:, 1:].flatten(0, 1),
                target=True,
            ).view(b, k, -1)

        predictions = torch.stack(predictions, dim=1)
        if not return_all_states and not return_aux and not return_direct:
            return predictions, targets, z_all[:, 0]
        result = [predictions, targets, z_all[:, 0]]
        if return_all_states:
            result.append(z_all)
        if return_aux:
            result.extend(
                [torch.stack(aux_predictions, dim=1), structured_all[:, 1:]]
            )
        if return_direct:
            result.extend(
                [torch.stack(direct_predictions, dim=1), structured_all[:, 1:]]
            )
        return tuple(result)


def vicreg_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    representations: Optional[torch.Tensor] = None,
    var_weight: float = 1.0,
    cov_weight: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Invariance on predictions plus VICReg regularisation on encoder states.

    The variance/covariance terms must regularise the representation, not the
    predictor output. Applying them to predictions fights invariance when the
    target changes slowly and can make the model worse than persistence.
    """
    invariance = F.mse_loss(predictions, targets)

    x = (predictions if representations is None else representations).reshape(
        -1, predictions.shape[-1]
    )
    std = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)
    variance = F.relu(1.0 - std).mean()

    centered = x - x.mean(dim=0, keepdim=True)
    cov = centered.t() @ centered / max(1, x.shape[0] - 1)
    off_diag = cov - torch.diag_embed(torch.diagonal(cov))
    covariance = off_diag.pow(2).sum() / x.shape[-1]

    loss = invariance + var_weight * variance + cov_weight * covariance
    return loss, {
        "invariance": float(invariance.detach()),
        "variance": float(variance.detach()),
        "covariance": float(covariance.detach()),
    }


class LinearProbe(nn.Module):
    def __init__(self, embed_dim: int, num_targets: int):
        super().__init__()
        self.linear = nn.Linear(embed_dim, num_targets)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(z)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
