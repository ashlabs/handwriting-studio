"""Generated handwriting trajectories and stroke segmentation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ReconstructedHandwriting:
    """Absolute handwriting coordinates and generation metadata."""

    text: str
    coordinates: NDArray[np.float64]
    stroke_endings: NDArray[np.bool_]
    completed: bool

    @property
    def number_of_points(self) -> int:
        """Return the number of trajectory points."""
        return self.coordinates.shape[0]

    @property
    def number_of_strokes(self) -> int:
        """Return the number of stroke segments."""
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


def split_handwriting_strokes(
    handwriting: ReconstructedHandwriting,
) -> tuple[NDArray[np.float64], ...]:
    """Split coordinates into strokes without connecting pen-up movements."""
    boundaries = np.flatnonzero(
        handwriting.stroke_endings[:-1]
    ) + 1

    return tuple(
        np.split(handwriting.coordinates, boundaries, axis=0)
    )