
"""Masked probabilistic loss for handwriting trajectory prediction.

Coordinate displacements are evaluated using bivariate Gaussian
mixture negative log-likelihood. Stroke and sequence termination
indicators are evaluated using binary cross-entropy with logits.

Padded positions are excluded from all loss components. The
deterministic initial coordinate displacement is excluded from
coordinate likelihood evaluation.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from handwriting_studio.mixture_density_head import (
    TrajectoryDistribution,
)


@dataclass(frozen=True)
class TrajectoryLossConfiguration:
    """Weights and positive-class weighting for trajectory losses."""

    coordinate_loss_weight: float = 1.0
    stroke_end_loss_weight: float = 1.0
    sequence_end_loss_weight: float = 1.0

    stroke_end_positive_weight: float = 1.0
    sequence_end_positive_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate loss weights and positive-class weights."""
        component_weights = (
            self.coordinate_loss_weight,
            self.stroke_end_loss_weight,
            self.sequence_end_loss_weight,
        )

        if any(
            not math.isfinite(weight) or weight < 0
            for weight in component_weights
        ):
            raise ValueError(
                "Loss component weights must be finite "
                "and nonnegative"
            )

        if not any(
            weight > 0
            for weight in component_weights
        ):
            raise ValueError(
                "At least one loss component must be enabled"
            )

        positive_weights = (
            self.stroke_end_positive_weight,
            self.sequence_end_positive_weight,
        )

        if any(
            not math.isfinite(weight) or weight <= 0
            for weight in positive_weights
        ):
            raise ValueError(
                "Positive-class weights must be finite "
                "and positive"
            )


@dataclass(frozen=True)
class TrajectoryLossResult:
    """Differentiable loss components and applicable point counts.

    All loss values are scalar tensors. Counts are scalar integer
    tensors on the same device.
    """

    total_loss: torch.Tensor
    coordinate_loss: torch.Tensor
    stroke_end_loss: torch.Tensor
    sequence_end_loss: torch.Tensor

    coordinate_point_count: torch.Tensor
    termination_point_count: torch.Tensor


def bivariate_gaussian_log_probability(
    target_coordinates: torch.Tensor,
    coordinate_means: torch.Tensor,
    coordinate_log_standard_deviations: torch.Tensor,
    coordinate_correlations: torch.Tensor,
) -> torch.Tensor:
    """Calculate log probability densities for Gaussian components.

    Shapes:
        target_coordinates: (..., 2).
        coordinate_means: (..., K, 2).
        coordinate_log_standard_deviations: (..., K, 2).
        coordinate_correlations: (..., K).

    Returns:
        Log probability densities with shape (..., K).
    """
    # Introduce a mixture component dimension for broadcasting.
    coordinate_errors = (
        target_coordinates.unsqueeze(-2)
        - coordinate_means
    )

    inverse_standard_deviations = torch.exp(
        -coordinate_log_standard_deviations
    )

    standardized_errors = (
        coordinate_errors
        * inverse_standard_deviations
    )

    horizontal_errors = standardized_errors[..., 0]
    vertical_errors = standardized_errors[..., 1]

    correlation_complement = (
        1.0 - coordinate_correlations.square()
    )

    # An equivalent, numerically stable quadratic form.
    conditional_vertical_errors = (
        vertical_errors
        - coordinate_correlations * horizontal_errors
    )

    quadratic_term = (
        horizontal_errors.square()
        + conditional_vertical_errors.square()
        / correlation_complement
    )

    log_normalization = (
        math.log(2.0 * math.pi)
        + coordinate_log_standard_deviations.sum(dim=-1)
        + 0.5 * torch.log(correlation_complement)
    )

    return (
        -log_normalization
        - 0.5 * quadratic_term
    )


def gaussian_mixture_negative_log_likelihood(
    target_coordinates: torch.Tensor,
    mixture_logits: torch.Tensor,
    coordinate_means: torch.Tensor,
    coordinate_log_standard_deviations: torch.Tensor,
    coordinate_correlations: torch.Tensor,
) -> torch.Tensor:
    """Calculate coordinate negative log-likelihood per point.

    Mixture probabilities and Gaussian probability densities
    are combined in logarithmic space.

    Returns:
        Negative log-likelihood values with shape (...,).
    """
    component_log_probabilities = (
        bivariate_gaussian_log_probability(
            target_coordinates=target_coordinates,
            coordinate_means=coordinate_means,
            coordinate_log_standard_deviations=(
                coordinate_log_standard_deviations
            ),
            coordinate_correlations=(
                coordinate_correlations
            ),
        )
    )

    mixture_log_probabilities = functional.log_softmax(
        mixture_logits,
        dim=-1,
    )

    combined_log_probability = torch.logsumexp(
        mixture_log_probabilities
        + component_log_probabilities,
        dim=-1,
    )

    return -combined_log_probability


class TrajectoryLoss(nn.Module):
    """Combined masked coordinate and termination loss."""

    def __init__(
        self,
        configuration: TrajectoryLossConfiguration = (
            TrajectoryLossConfiguration()
        ),
    ) -> None:
        """Initialize loss configuration and weighting buffers."""
        super().__init__()

        self.configuration = configuration

        self.register_buffer(
            "stroke_end_positive_weight",
            torch.tensor(
                configuration.stroke_end_positive_weight,
                dtype=torch.float32,
            ),
        )

        self.register_buffer(
            "sequence_end_positive_weight",
            torch.tensor(
                configuration.sequence_end_positive_weight,
                dtype=torch.float32,
            ),
        )

    @staticmethod
    def validate_inputs(
        distribution: TrajectoryDistribution,
        trajectory_targets: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
    ) -> None:
        """Validate prediction, target, and mask compatibility."""
        if (
            trajectory_targets.ndim != 3
            or trajectory_targets.shape[-1] != 4
            or not trajectory_targets.is_floating_point()
        ):
            raise ValueError(
                "Trajectory targets must be floating-point "
                "tensors with shape (B, T, 4)"
            )

        batch_size, sequence_length, _ = (
            trajectory_targets.shape
        )

        if batch_size == 0 or sequence_length < 2:
            raise ValueError(
                "Trajectory targets must contain samples "
                "and at least two positions"
            )

        expected_sequence_shape = (
            batch_size,
            sequence_length,
        )

        if (
            trajectory_padding_mask.shape
            != expected_sequence_shape
            or trajectory_padding_mask.dtype != torch.bool
        ):
            raise ValueError(
                "Trajectory padding mask must be Boolean "
                "with shape (B, T)"
            )

        mixture_shape = distribution.mixture_logits.shape

        if (
            len(mixture_shape) != 3
            or mixture_shape[:2] != expected_sequence_shape
            or mixture_shape[-1] == 0
        ):
            raise ValueError(
                "Mixture logits have incompatible dimensions"
            )

        coordinate_shape = (
            *mixture_shape,
            2,
        )

        if (
            distribution.coordinate_means.shape
            != coordinate_shape
            or distribution
            .coordinate_log_standard_deviations.shape
            != coordinate_shape
            or distribution.coordinate_correlations.shape
            != mixture_shape
        ):
            raise ValueError(
                "Gaussian component dimensions are incompatible"
            )

        if (
            distribution.stroke_end_logits.shape
            != expected_sequence_shape
            or distribution.sequence_end_logits.shape
            != expected_sequence_shape
        ):
            raise ValueError(
                "Termination logits have incompatible dimensions"
            )

        if any(
            tensor.device != trajectory_targets.device
            for tensor in (
                trajectory_padding_mask,
                distribution.mixture_logits,
                distribution.coordinate_means,
                distribution.coordinate_log_standard_deviations,
                distribution.coordinate_correlations,
                distribution.stroke_end_logits,
                distribution.sequence_end_logits,
            )
        ):
            raise ValueError(
                "Predictions, targets, and masks must use "
                "the same device"
            )

    def forward(
        self,
        distribution: TrajectoryDistribution,
        trajectory_targets: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
    ) -> TrajectoryLossResult:
        """Calculate masked probabilistic trajectory losses.

        Args:
            distribution: Predicted Gaussian mixture parameters
                and termination logits.
            trajectory_targets: Ground-truth features with shape
                (B, T, 4).
            trajectory_padding_mask: Boolean padding mask with
                shape (B, T). True identifies excluded positions.

        Returns:
            Differentiable total and component losses.
        """
        self.validate_inputs(
            distribution=distribution,
            trajectory_targets=trajectory_targets,
            trajectory_padding_mask=(
                trajectory_padding_mask
            ),
        )

        termination_mask = ~trajectory_padding_mask

        coordinate_mask = termination_mask.clone()

        # The first point has a deterministic zero displacement.
        coordinate_mask[:, 0] = False

        coordinate_point_count = coordinate_mask.sum()

        termination_point_count = termination_mask.sum()

        # Select applicable positions before calculating likelihoods
        # so padded predictions cannot contribute to the objective.
        coordinate_losses = (
            gaussian_mixture_negative_log_likelihood(
                target_coordinates=trajectory_targets[
                    ..., :2
                ][coordinate_mask],
                mixture_logits=distribution.mixture_logits[
                    coordinate_mask
                ],
                coordinate_means=distribution.coordinate_means[
                    coordinate_mask
                ],
                coordinate_log_standard_deviations=(
                    distribution.coordinate_log_standard_deviations[
                        coordinate_mask
                    ]
                ),
                coordinate_correlations=(
                    distribution.coordinate_correlations[
                        coordinate_mask
                    ]
                ),
            )
        )

        coordinate_loss = (
            coordinate_losses.sum()
            / coordinate_point_count.clamp_min(1)
        )

        stroke_end_loss = (
            functional.binary_cross_entropy_with_logits(
                distribution.stroke_end_logits[
                    termination_mask
                ],
                trajectory_targets[..., 2][
                    termination_mask
                ],
                pos_weight=self.stroke_end_positive_weight,
                reduction="sum",
            )
            / termination_point_count.clamp_min(1)
        )

        sequence_end_loss = (
            functional.binary_cross_entropy_with_logits(
                distribution.sequence_end_logits[
                    termination_mask
                ],
                trajectory_targets[..., 3][
                    termination_mask
                ],
                pos_weight=self.sequence_end_positive_weight,
                reduction="sum",
            )
            / termination_point_count.clamp_min(1)
        )

        total_loss = (
            self.configuration.coordinate_loss_weight
            * coordinate_loss
            + self.configuration.stroke_end_loss_weight
            * stroke_end_loss
            + self.configuration.sequence_end_loss_weight
            * sequence_end_loss
        )

        return TrajectoryLossResult(
            total_loss=total_loss,
            coordinate_loss=coordinate_loss,
            stroke_end_loss=stroke_end_loss,
            sequence_end_loss=sequence_end_loss,
            coordinate_point_count=coordinate_point_count,
            termination_point_count=termination_point_count,
        )
