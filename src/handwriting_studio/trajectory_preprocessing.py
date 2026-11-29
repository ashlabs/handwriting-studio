
"""Prepare handwriting trajectories for generative sequence modeling.

Absolute pen coordinates are converted into relative displacements
and normalized using a shared root mean square scaling factor.

Stroke boundaries are preserved, and a sequence-ending feature is
introduced to distinguish stroke termination from sequence completion.

Normalization parameters must be fitted using training trajectories
only.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class NormalizationParameters:
    """Parameters used to normalize pen displacements.

    Attributes:
        shared_scale: Positive root mean square scaling factor
            applied identically to horizontal and vertical movements.
    """

    shared_scale: float

    def __post_init__(self) -> None:
        """Validate the normalization scaling factor."""
        if (
            not np.isfinite(self.shared_scale)
            or self.shared_scale <= 0
        ):
            raise ValueError(
                "Shared scale must be finite and positive"
            )


@dataclass(frozen=True)
class PreprocessedTrajectory:
    """Normalized handwriting trajectory and reconstruction metadata.

    Attributes:
        features: Float32 array with shape
            (number_of_points, 4).

            Feature columns:
                0: Normalized horizontal displacement.
                1: Normalized vertical displacement.
                2: Stroke-ending indicator.
                3: Sequence-ending indicator.

        origin: Original coordinates of the first pen point.
            Retained for reconstruction and validation.
            The origin is not a model input.
    """

    features: NDArray[np.float32]
    origin: NDArray[np.float64]


def validate_drawing(
    drawing: NDArray[np.float64]
) -> None:
    """Verify the drawing properties required for preprocessing.

    Args:
        drawing: Absolute handwriting coordinates and stroke states.

    Raises:
        ValueError: If the drawing contains invalid dimensions,
            numerical values, or stroke states.
    """
    if (
        drawing.ndim != 2
        or drawing.shape[1] != 3
        or drawing.shape[0] < 2
    ):
        raise ValueError(
            "Drawing must have shape (number_of_points, 3) "
            "with at least two points"
        )

    if not np.isfinite(drawing).all():
        raise ValueError(
            "Drawing contains nonfinite values"
        )

    if not np.isin(drawing[:, 2], [0, 1]).all():
        raise ValueError(
            "Drawing contains invalid stroke states"
        )

    if drawing[-1, 2] != 1:
        raise ValueError(
            "Final drawing point must terminate a stroke"
        )


def calculate_relative_displacements(
    drawing: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Convert absolute coordinates into relative pen displacements.

    The first displacement is zero. Subsequent displacements
    represent movement from the preceding pen point, including
    repositioning between strokes.

    Args:
        drawing: Array of shape (number_of_points, 3).

    Returns:
        Array of shape (number_of_points, 2).
    """
    validate_drawing(drawing)

    coordinates = drawing[:, :2]

    displacements = np.zeros(
        coordinates.shape,
        dtype=np.float64
    )

    displacements[1:] = np.diff(
        coordinates,
        axis=0
    )

    if not np.isfinite(displacements).all():
        raise ValueError(
            "Relative displacements contain nonfinite values"
        )

    return displacements


def fit_normalization_parameters(
    training_drawings: Iterable[NDArray[np.float64]]
) -> NormalizationParameters:
    """Calculate shared normalization parameters from training data.

    The scaling factor is the root mean square of all horizontal
    and vertical displacement values.

    The artificial zero displacement at the beginning of each
    trajectory is excluded from the calculation.

    Statistics are accumulated incrementally to avoid retaining
    all training trajectories in memory.

    Args:
        training_drawings: Iterable containing training drawings only.

    Returns:
        Fitted normalization parameters.

    Raises:
        ValueError: If no usable movements exist or the resulting
            scaling factor is invalid.
    """
    squared_displacement_sum = 0.0
    number_of_coordinate_values = 0

    for drawing in training_drawings:
        displacements = calculate_relative_displacements(
            drawing
        )[1:]

        squared_displacement_sum += float(
            np.sum(
                np.square(displacements),
                dtype=np.float64
            )
        )

        number_of_coordinate_values += displacements.size

    if number_of_coordinate_values == 0:
        raise ValueError(
            "No training pen movements available"
        )

    shared_scale = float(
        np.sqrt(
            squared_displacement_sum
            / number_of_coordinate_values
        )
    )

    return NormalizationParameters(
        shared_scale=shared_scale
    )


def preprocess_trajectory(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> PreprocessedTrajectory:
    """Convert a handwriting drawing into model-ready features.

    The transformation removes absolute translation, preserves
    relative geometry, normalizes pen movements, and encodes
    sequence completion.

    Args:
        drawing: Array of shape (number_of_points, 3).
        normalization: Previously fitted normalization parameters.

    Returns:
        Normalized trajectory and original coordinate origin.
    """
    displacements = calculate_relative_displacements(
        drawing
    )

    number_of_points = len(drawing)

    features = np.zeros(
        (number_of_points, 4),
        dtype=np.float32
    )

    features[:, :2] = (
        displacements / normalization.shared_scale
    )

    # Preserve the original stroke-ending indicators.
    features[:, 2] = drawing[:, 2]

    # Sequence completion occurs only at the final pen point.
    features[-1, 3] = 1.0

    if not np.isfinite(features).all():
        raise ValueError(
            "Preprocessed features contain nonfinite values"
        )

    origin = drawing[0, :2].astype(
        np.float64,
        copy=True
    )

    return PreprocessedTrajectory(
        features=features,
        origin=origin
    )


def reconstruct_trajectory(
    trajectory: PreprocessedTrajectory,
    normalization: NormalizationParameters,
    restore_origin: bool = True
) -> NDArray[np.float64]:
    """Reconstruct absolute coordinates from preprocessed features.

    Normalized displacements are converted back to their original
    scale and accumulated sequentially.

    Args:
        trajectory: Preprocessed handwriting trajectory.
        normalization: Parameters used during preprocessing.
        restore_origin: Restore the original starting coordinates.
            When False, coordinates remain relative to the origin.

    Returns:
        Reconstructed drawing of shape (number_of_points, 3).

    Raises:
        ValueError: If the trajectory features or origin are invalid.
    """
    features = trajectory.features

    if (
        features.ndim != 2
        or features.shape[1] != 4
        or features.shape[0] == 0
    ):
        raise ValueError(
            "Trajectory features must have shape "
            "(number_of_points, 4)"
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Trajectory features contain nonfinite values"
        )

    if not np.isin(features[:, 2:], [0, 1]).all():
        raise ValueError(
            "Trajectory contains invalid termination indicators"
        )

    if (
        np.any(features[:-1, 3] != 0)
        or features[-1, 3] != 1
        or features[-1, 2] != 1
    ):
        raise ValueError(
            "Trajectory contains invalid sequence termination"
        )

    displacements = (
        features[:, :2].astype(np.float64)
        * normalization.shared_scale
    )

    coordinates = np.cumsum(
        displacements,
        axis=0,
        dtype=np.float64
    )

    if restore_origin:
        if (
            trajectory.origin.shape != (2,)
            or not np.isfinite(trajectory.origin).all()
        ):
            raise ValueError(
                "Trajectory origin must contain two finite values"
            )

        coordinates += trajectory.origin

    drawing = np.column_stack(
        (coordinates, features[:, 2])
    )

    if not np.isfinite(drawing).all():
        raise ValueError(
            "Reconstructed drawing contains nonfinite values"
        )

    return drawing
