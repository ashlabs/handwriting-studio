
"""Training objective for alignment-guided handwriting generation."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from handwriting_studio.alignment_guided_model import (
    AlignmentGuidedPrediction,
)
from handwriting_studio.trajectory_loss import (
    TrajectoryLoss,
    TrajectoryLossConfiguration,
    TrajectoryLossResult,
)


@dataclass(frozen=True)
class CharacterCompletionLossConfiguration:
    """Configure character completion supervision."""

    loss_weight: float = 1.0
    positive_class_weight: float = 5.0

    def __post_init__(self) -> None:
        """Validate loss configuration values."""
        for value in (
            self.loss_weight,
            self.positive_class_weight,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "Character completion loss weights "
                    "must be finite and positive"
                )


@dataclass(frozen=True)
class AlignmentGuidedLossResult:
    """Combined trajectory and character completion losses."""

    total_loss: torch.Tensor
    trajectory_loss: TrajectoryLossResult
    character_completion_loss: torch.Tensor
    character_completion_point_count: torch.Tensor


class AlignmentGuidedLoss(nn.Module):
    """Optimize trajectory prediction and character progression."""

    def __init__(
        self,
        trajectory_configuration: TrajectoryLossConfiguration,
        character_configuration: (
            CharacterCompletionLossConfiguration
        ) = CharacterCompletionLossConfiguration(),
    ) -> None:
        """Initialize trajectory and character completion objectives."""
        super().__init__()

        self.trajectory_loss = TrajectoryLoss(
            trajectory_configuration
        )

        self.character_configuration = (
            character_configuration
        )

        self.register_buffer(
            "character_positive_weight",
            torch.tensor(
                character_configuration.positive_class_weight,
                dtype=torch.float32,
            ),
        )

    def forward(
        self,
        prediction: AlignmentGuidedPrediction,
        trajectory_targets: torch.Tensor,
        character_completion_targets: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
    ) -> AlignmentGuidedLossResult:
        """Calculate losses over valid trajectory positions.

        Character completion logits and targets have shape
        (B, T). Padded positions are excluded from the
        character completion objective.
        """
        logits = (
            prediction.character_completion_logits
        )

        if not (
            logits.shape
            == character_completion_targets.shape
            == trajectory_padding_mask.shape
        ):
            raise ValueError(
                "Character completion dimensions do not match"
            )

        trajectory_result = self.trajectory_loss(
            distribution=prediction.trajectory,
            trajectory_targets=trajectory_targets,
            trajectory_padding_mask=trajectory_padding_mask,
        )

        valid_mask = ~trajectory_padding_mask

        valid_logits = logits[valid_mask]

        valid_targets = (
            character_completion_targets[valid_mask]
        )

        point_count = valid_mask.sum()

        if valid_logits.numel() == 0:
            raise ValueError(
                "No valid character completion targets"
            )

        character_loss = (
            functional.binary_cross_entropy_with_logits(
                valid_logits,
                valid_targets,
                pos_weight=self.character_positive_weight,
                reduction="mean",
            )
        )

        total_loss = (
            trajectory_result.total_loss
            + self.character_configuration.loss_weight
            * character_loss
        )

        return AlignmentGuidedLossResult(
            total_loss=total_loss,
            trajectory_loss=trajectory_result,
            character_completion_loss=character_loss,
            character_completion_point_count=point_count,
        )
