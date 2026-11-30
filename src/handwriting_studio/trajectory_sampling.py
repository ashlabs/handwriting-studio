
"""Seeded sampling from predicted handwriting trajectory distributions.

Sampling is performed using a dedicated CPU random generator to
provide independent, reproducible random streams without modifying
the global PyTorch random generator.
"""

import math

import torch

from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.mixture_density_head import (
    TrajectoryDistribution,
)


def sample_correlated_displacement(
    coordinate_mean: torch.Tensor,
    coordinate_standard_deviation: torch.Tensor,
    coordinate_correlation: torch.Tensor,
    temperature: float,
    random_generator: torch.Generator,
) -> torch.Tensor:
    """Sample a two-dimensional correlated Gaussian displacement.

    Args:
        coordinate_mean: Horizontal and vertical means, shape (2,).
        coordinate_standard_deviation: Coordinate scales, shape (2,).
        coordinate_correlation: Scalar correlation coefficient.
        temperature: Positive Gaussian variance multiplier.
        random_generator: Dedicated CPU random generator.

    Returns:
        Sampled Float32 coordinate displacement with shape (2,).
    """
    mean = coordinate_mean.detach().to(
        device="cpu",
        dtype=torch.float32,
    )

    standard_deviation = (
        coordinate_standard_deviation.detach().to(
            device="cpu",
            dtype=torch.float32,
        )
    )

    correlation = coordinate_correlation.detach().to(
        device="cpu",
        dtype=torch.float32,
    )

    if mean.shape != (2,):
        raise ValueError(
            "Coordinate mean must have shape (2,)"
        )

    if standard_deviation.shape != (2,):
        raise ValueError(
            "Standard deviation must have shape (2,)"
        )

    if correlation.ndim != 0:
        raise ValueError(
            "Coordinate correlation must be scalar"
        )

    if (
        not torch.isfinite(mean).all().item()
        or not torch.isfinite(standard_deviation).all().item()
        or not torch.isfinite(correlation).item()
    ):
        raise FloatingPointError(
            "Gaussian parameters must be finite"
        )

    if not torch.all(
        standard_deviation > 0
    ).item():
        raise ValueError(
            "Standard deviations must be positive"
        )

    if not -1.0 < correlation.item() < 1.0:
        raise ValueError(
            "Correlation must be between -1 and 1"
        )

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "Temperature must be finite and positive"
        )

    independent_noise = torch.randn(
        2,
        generator=random_generator,
        dtype=torch.float32,
        device="cpu",
    )

    correlated_noise = torch.stack([
        independent_noise[0],
        (
            correlation * independent_noise[0]
            + torch.sqrt(1.0 - correlation.square())
            * independent_noise[1]
        ),
    ])

    displacement = (
        mean
        + standard_deviation
        * math.sqrt(temperature)
        * correlated_noise
    )

    if not torch.isfinite(displacement).all().item():
        raise FloatingPointError(
            "Sampled displacement is nonfinite"
        )

    return displacement


def sample_trajectory_point(
    distribution: TrajectoryDistribution,
    configuration: GenerationConfiguration,
    random_generator: torch.Generator,
    point_index: int,
) -> torch.Tensor:
    """Sample the next point from the final decoder position.

    Args:
        distribution: Probabilistic predictions for one sequence.
        configuration: Sampling and termination settings.
        random_generator: Dedicated CPU random generator.
        point_index: Zero-based generated trajectory position.

    Returns:
        Float32 tensor with shape (4,) containing horizontal
        displacement, vertical displacement, stroke-end indicator,
        and sequence-end indicator.
    """
    if type(point_index) is not int or point_index < 0:
        raise ValueError(
            "Point index must be a nonnegative integer"
        )

    if (
        distribution.mixture_logits.ndim != 3
        or distribution.mixture_logits.shape[0] != 1
        or distribution.mixture_logits.shape[1] == 0
    ):
        raise ValueError(
            "Sampling requires one nonempty prediction sequence"
        )

    if point_index >= configuration.maximum_points:
        raise ValueError(
            "Point index exceeds the generation capacity"
        )

    mixture_logits = (
        distribution.mixture_logits[0, -1]
        .detach()
        .to(device="cpu", dtype=torch.float32)
    )

    if not torch.isfinite(mixture_logits).all().item():
        raise FloatingPointError(
            "Mixture logits must be finite"
        )

    mixture_probabilities = torch.softmax(
        mixture_logits / configuration.temperature,
        dim=-1,
    )

    # The first coordinate displacement is deterministic.
    # Subsequent points are sampled from the Gaussian mixture.
    if point_index == 0:
        displacement = torch.zeros(
            2,
            dtype=torch.float32,
        )
    else:
        component_index = int(
            torch.multinomial(
                mixture_probabilities,
                num_samples=1,
                generator=random_generator,
            ).item()
        )

        displacement = sample_correlated_displacement(
            coordinate_mean=(
                distribution.coordinate_means[
                    0, -1, component_index
                ]
            ),
            coordinate_standard_deviation=(
                distribution.coordinate_standard_deviations[
                    0, -1, component_index
                ]
            ),
            coordinate_correlation=(
                distribution.coordinate_correlations[
                    0, -1, component_index
                ]
            ),
            temperature=configuration.temperature,
            random_generator=random_generator,
        )

    stroke_end_logit = (
        distribution.stroke_end_logits[0, -1]
        .detach()
        .cpu()
    )

    sequence_end_logit = (
        distribution.sequence_end_logits[0, -1]
        .detach()
        .cpu()
    )

    if (
        not torch.isfinite(stroke_end_logit).item()
        or not torch.isfinite(sequence_end_logit).item()
    ):
        raise FloatingPointError(
            "Termination logits must be finite"
        )

    stroke_end_probability = (
        stroke_end_logit.sigmoid().item()
    )

    sequence_end_probability = (
        sequence_end_logit.sigmoid().item()
    )

    stroke_end = (
        stroke_end_probability
        >= configuration.stroke_end_threshold
    )

    sequence_end = (
        point_index + 1 >= configuration.minimum_points
        and sequence_end_probability
        >= configuration.sequence_end_threshold
    )

    # A naturally completed sequence must also end its final stroke.
    if sequence_end:
        stroke_end = True

    return torch.tensor(
        [
            displacement[0].item(),
            displacement[1].item(),
            float(stroke_end),
            float(sequence_end),
        ],
        dtype=torch.float32,
    )
