
"""Probabilistic output head for handwriting trajectory prediction.

Transformer decoder representations are projected into parameters
of a bivariate Gaussian mixture distribution and two Bernoulli
termination distributions.

Constrained parameter transformations maintain valid probability
distributions and improve numerical stability.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as functional

from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)


@dataclass(frozen=True)
class TrajectoryDistribution:
    """Probability distribution parameters for trajectory prediction.

    B denotes batch size, T denotes trajectory sequence length,
    and K denotes the number of Gaussian mixture components.

    Attributes:
        mixture_logits: Unnormalized mixture weights, shape (B, T, K).
        coordinate_means: Coordinate means, shape (B, T, K, 2).
        coordinate_log_standard_deviations: Constrained log standard
            deviations, shape (B, T, K, 2).
        coordinate_correlations: Coordinate correlations,
            shape (B, T, K).
        stroke_end_logits: Stroke termination logits, shape (B, T).
        sequence_end_logits: Sequence termination logits, shape (B, T).
    """

    mixture_logits: torch.Tensor

    coordinate_means: torch.Tensor

    coordinate_log_standard_deviations: torch.Tensor

    coordinate_correlations: torch.Tensor

    stroke_end_logits: torch.Tensor

    sequence_end_logits: torch.Tensor

    @property
    def mixture_probabilities(self) -> torch.Tensor:
        """Return normalized Gaussian mixture probabilities."""
        return functional.softmax(
            self.mixture_logits,
            dim=-1,
        )

    @property
    def mixture_log_probabilities(self) -> torch.Tensor:
        """Return numerically stable log mixture probabilities."""
        return functional.log_softmax(
            self.mixture_logits,
            dim=-1,
        )

    @property
    def coordinate_standard_deviations(
        self,
    ) -> torch.Tensor:
        """Return strictly positive coordinate standard deviations."""
        return torch.exp(
            self.coordinate_log_standard_deviations
        )

    @property
    def stroke_end_probabilities(self) -> torch.Tensor:
        """Return stroke termination probabilities."""
        return torch.sigmoid(
            self.stroke_end_logits
        )

    @property
    def sequence_end_probabilities(self) -> torch.Tensor:
        """Return handwriting sequence termination probabilities."""
        return torch.sigmoid(
            self.sequence_end_logits
        )


class MixtureDensityHead(nn.Module):
    """Predict distributions over the next handwriting trajectory point.

    Input:
        Transformer representations with shape (B, T, D).

    Output:
        Structured bivariate Gaussian mixture parameters and
        Bernoulli termination logits.
    """

    def __init__(
        self,
        configuration: HandwritingModelConfiguration,
    ) -> None:
        """Initialize the trainable probabilistic output projection."""
        super().__init__()

        self.configuration = configuration

        self.output_projection = nn.Linear(
            in_features=configuration.model_dimension,
            out_features=configuration.output_dimension,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the probabilistic output projection.

        A small initial weight scale produces moderate coordinate
        means and distribution parameters before training.
        """
        nn.init.normal_(
            self.output_projection.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.zeros_(
            self.output_projection.bias
        )

    def transform_parameters(
        self,
        raw_parameters: torch.Tensor,
    ) -> TrajectoryDistribution:
        """Transform unconstrained outputs into valid distributions.

        Args:
            raw_parameters: Linear projection outputs with shape
                (B, T, 6 * K + 2).

        Returns:
            Structured and constrained distribution parameters.
        """
        if (
            raw_parameters.ndim != 3
            or raw_parameters.shape[-1]
            != self.configuration.output_dimension
            or not raw_parameters.is_floating_point()
        ):
            raise ValueError(
                "Raw parameters must be floating-point tensors "
                "with the configured output dimension"
            )

        number_of_components = (
            self.configuration.mixture_components
        )

        # Each group contains K parameters, one per
        # bivariate Gaussian mixture component.
        (
            mixture_logits,
            horizontal_means,
            vertical_means,
            horizontal_log_standard_deviations,
            vertical_log_standard_deviations,
            raw_correlations,
            stroke_end_logits,
            sequence_end_logits,
        ) = torch.split(
            raw_parameters,
            [
                number_of_components,
                number_of_components,
                number_of_components,
                number_of_components,
                number_of_components,
                number_of_components,
                1,
                1,
            ],
            dim=-1,
        )

        # Shape: (B, T, K, 2).
        coordinate_means = torch.stack(
            (
                horizontal_means,
                vertical_means,
            ),
            dim=-1,
        )

        coordinate_log_standard_deviations = (
            torch.stack(
                (
                    horizontal_log_standard_deviations,
                    vertical_log_standard_deviations,
                ),
                dim=-1,
            )
        )

        coordinate_log_standard_deviations = (
            torch.clamp(
                coordinate_log_standard_deviations,
                min=(
                    self.configuration
                    .minimum_log_standard_deviation
                ),
                max=(
                    self.configuration
                    .maximum_log_standard_deviation
                ),
            )
        )

        # Shape: (B, T, K).
        coordinate_correlations = (
            torch.tanh(raw_correlations)
            * self.configuration.correlation_limit
        )

        return TrajectoryDistribution(
            mixture_logits=mixture_logits,
            coordinate_means=coordinate_means,
            coordinate_log_standard_deviations=(
                coordinate_log_standard_deviations
            ),
            coordinate_correlations=coordinate_correlations,
            stroke_end_logits=(
                stroke_end_logits.squeeze(-1)
            ),
            sequence_end_logits=(
                sequence_end_logits.squeeze(-1)
            ),
        )

    def forward(
        self,
        decoder_representations: torch.Tensor,
    ) -> TrajectoryDistribution:
        """Predict trajectory probability distribution parameters.

        Args:
            decoder_representations: Floating-point contextual
                representations with shape (B, T, D).

        Returns:
            Structured probabilistic trajectory predictions.
        """
        if (
            decoder_representations.ndim != 3
            or decoder_representations.shape[-1]
            != self.configuration.model_dimension
            or not decoder_representations.is_floating_point()
        ):
            raise ValueError(
                "Decoder representations must be floating-point "
                "tensors with the configured model dimension"
            )

        raw_parameters = self.output_projection(
            decoder_representations
        )

        return self.transform_parameters(
            raw_parameters
        )
