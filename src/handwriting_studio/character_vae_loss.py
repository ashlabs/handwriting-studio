"""Loss functions for the character trajectory variational autoencoder."""

from dataclasses import dataclass

import torch
from torch.nn import functional

from handwriting_studio.character_trajectory_vae import (
    CharacterVAEOutput,
)


@dataclass(frozen=True)
class CharacterVAELossResult:
    """Individual and combined variational training losses."""

    total_loss: torch.Tensor
    coordinate_loss: torch.Tensor
    stroke_end_loss: torch.Tensor
    kl_divergence: torch.Tensor


def calculate_character_vae_loss(
    output: CharacterVAEOutput,
    targets: torch.Tensor,
    kl_weight: float = 0.001,
    stroke_loss_weight: float = 0.25,
    stroke_positive_weight: float = 5.0,
) -> CharacterVAELossResult:
    """Calculate geometry, stroke-ending, and latent regularization losses."""
    coordinate_loss = functional.mse_loss(
        output.prediction.coordinates,
        targets[:, :, :2],
    )

    positive_weight = targets.new_tensor(stroke_positive_weight)

    stroke_end_loss = functional.binary_cross_entropy_with_logits(
        output.prediction.stroke_end_logits,
        targets[:, :, 2],
        pos_weight=positive_weight,
    )

    kl_divergence = (
        -0.5
        * (
            1
            + output.latent_log_variance
            - output.latent_mean.square()
            - output.latent_log_variance.exp()
        )
        .sum(dim=1)
        .mean()
    )

    total_loss = (
        coordinate_loss
        + stroke_loss_weight * stroke_end_loss
        + kl_weight * kl_divergence
    )

    return CharacterVAELossResult(
        total_loss=total_loss,
        coordinate_loss=coordinate_loss,
        stroke_end_loss=stroke_end_loss,
        kl_divergence=kl_divergence,
    )
