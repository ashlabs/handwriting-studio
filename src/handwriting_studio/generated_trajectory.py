"""Reconstruction of model-generated handwriting trajectories.

Generated coordinate displacements are restored using the shared
training normalization scale. Natural and incomplete termination
states are preserved without modifying predicted termination flags.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from handwriting_studio.generation_engine import GenerationResult
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
)


@dataclass(frozen=True)
class ReconstructedHandwriting:
    """Absolute handwriting coordinates and generation metadata."""

    text: str
    coordinates: NDArray[np.float64]
    stroke_endings: NDArray[np.bool_]
    completed: bool

    @property
    def number_of_points(self) -> int:
        """Return the number of generated trajectory points."""
        return self.coordinates.shape[0]

    @property
    def number_of_strokes(self) -> int:
        """Return the number of reconstructed stroke segments."""
        return int(self.stroke_endings.sum()) + int(
            not self.stroke_endings[-1]
        )

    @property
    def width(self) -> float:
        """Return the horizontal extent of the handwriting."""
        return float(np.ptp(self.coordinates[:, 0]))

    @property
    def height(self) -> float:
        """Return the vertical extent of the handwriting."""
        return float(np.ptp(self.coordinates[:, 1]))


def reconstruct_generated_handwriting(
    result: GenerationResult,
    normalization: NormalizationParameters,
) -> ReconstructedHandwriting:
    """Restore absolute coordinates from generated trajectory features.

    Args:
        result: Generated trajectory with features of shape (T, 4).
        normalization: Shared scale fitted on the training partition.

    Returns:
        Absolute Float64 coordinates with shape (T, 2), predicted
        stroke endings, and the original generation completion state.
    """
    features = (
        result.trajectory_features
        .detach()
        .cpu()
        .numpy()
    )

    if (
        features.ndim != 2
        or features.shape[1] != 4
        or features.shape[0] < 2
    ):
        raise ValueError(
            "Generated trajectory must have shape (T, 4) "
            "with at least two points"
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Generated trajectory contains nonfinite values"
        )

    if not np.isin(features[:, 2:], [0, 1]).all():
        raise ValueError(
            "Termination indicators must be binary"
        )

    if not np.array_equal(
        features[0, :2],
        np.zeros(2),
    ):
        raise ValueError(
            "Initial coordinate displacement must be zero"
        )

    sequence_endings = features[:, 3]

    if np.any(sequence_endings[:-1] != 0):
        raise ValueError(
            "Sequence termination cannot precede the final point"
        )

    if result.completed:
        if (
            sequence_endings[-1] != 1
            or features[-1, 2] != 1
        ):
            raise ValueError(
                "Completed generation must end its sequence "
                "and final stroke"
            )

    elif np.any(sequence_endings != 0):
        raise ValueError(
            "Incomplete generation cannot contain "
            "sequence termination"
        )

    displacements = (
        features[:, :2].astype(np.float64)
        * normalization.shared_scale
    )

    coordinates = np.cumsum(
        displacements,
        axis=0,
        dtype=np.float64,
    )

    if not np.isfinite(coordinates).all():
        raise FloatingPointError(
            "Reconstructed coordinates are nonfinite"
        )

    stroke_endings = (
        features[:, 2].astype(np.bool_)
    )

    coordinates.setflags(write=False)
    stroke_endings.setflags(write=False)

    return ReconstructedHandwriting(
        text=result.text,
        coordinates=coordinates,
        stroke_endings=stroke_endings,
        completed=result.completed,
    )


def split_handwriting_strokes(
    handwriting: ReconstructedHandwriting,
) -> tuple[NDArray[np.float64], ...]:
    """Split absolute coordinates at predicted stroke endings.

    Incomplete final strokes and single-point strokes are retained.
    Pen-up movements are excluded from rendered stroke connections.
    """
    stroke_end_indices = (
        np.flatnonzero(handwriting.stroke_endings) + 1
    )

    boundaries = [
        int(index)
        for index in stroke_end_indices
        if index < handwriting.number_of_points
    ]

    strokes = np.split(
        handwriting.coordinates,
        boundaries,
        axis=0,
    )

    return tuple(strokes)