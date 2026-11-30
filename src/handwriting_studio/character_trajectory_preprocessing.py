
"""Prepare fixed-length character-local pen trajectories."""

import numpy as np
from numpy.typing import NDArray


CHARACTER_POINT_COUNT = 48

SUPPORTED_CHARACTERS = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
)


def extract_character_strokes(
    drawing: NDArray[np.float64],
    alignment_indices: NDArray[np.int64],
    character_index: int,
) -> list[NDArray[np.float64]]:
    """Extract character strokes without joining discontinuities."""
    selected_indices = np.flatnonzero(
        alignment_indices == character_index
    )

    if selected_indices.size == 0:
        return []

    strokes = []
    current_stroke = []
    previous_index = None

    for point_index in selected_indices:
        if previous_index is not None:
            discontinuous = (
                point_index != previous_index + 1
            )

            stroke_ended = (
                drawing[previous_index, 2] == 1
            )

            if discontinuous or stroke_ended:
                strokes.append(
                    np.asarray(
                        current_stroke,
                        dtype=np.float64,
                    )
                )

                current_stroke = []

        current_stroke.append(
            drawing[point_index, :2]
        )

        previous_index = point_index

    if current_stroke:
        strokes.append(
            np.asarray(
                current_stroke,
                dtype=np.float64,
            )
        )

    return strokes


def calculate_stroke_length(
    stroke: NDArray[np.float64],
) -> float:
    """Calculate the total arc length of a stroke."""
    return float(
        np.linalg.norm(
            np.diff(stroke, axis=0),
            axis=1,
        ).sum()
    )


def resample_stroke(
    stroke: NDArray[np.float64],
    number_of_points: int,
) -> NDArray[np.float64]:
    """Resample a stroke using arc-length interpolation."""
    if number_of_points <= 0:
        raise ValueError(
            "Point count must be positive"
        )

    if len(stroke) == 1:
        return np.repeat(
            stroke,
            number_of_points,
            axis=0,
        )

    segment_lengths = np.linalg.norm(
        np.diff(stroke, axis=0),
        axis=1,
    )

    cumulative_lengths = np.concatenate(
        ([0.0], np.cumsum(segment_lengths))
    )

    # Remove consecutive duplicate coordinate positions.
    unique_mask = np.concatenate(
        ([True], np.diff(cumulative_lengths) > 0)
    )

    cumulative_lengths = cumulative_lengths[
        unique_mask
    ]

    unique_coordinates = stroke[unique_mask]

    if cumulative_lengths[-1] == 0:
        return np.repeat(
            stroke[:1],
            number_of_points,
            axis=0,
        )

    target_lengths = np.linspace(
        0.0,
        cumulative_lengths[-1],
        number_of_points,
    )

    return np.column_stack((
        np.interp(
            target_lengths,
            cumulative_lengths,
            unique_coordinates[:, 0],
        ),
        np.interp(
            target_lengths,
            cumulative_lengths,
            unique_coordinates[:, 1],
        ),
    ))


def allocate_stroke_points(
    strokes: list[NDArray[np.float64]],
    total_points: int,
) -> NDArray[np.int64]:
    """Allocate resampling points while preserving every stroke."""
    if not strokes:
        raise ValueError("No strokes supplied")

    minimum_counts = np.asarray(
        [
            1 if len(stroke) == 1 else 2
            for stroke in strokes
        ],
        dtype=np.int64,
    )

    remaining_points = (
        total_points - int(minimum_counts.sum())
    )

    if remaining_points < 0:
        raise ValueError(
            "Point budget cannot preserve all strokes"
        )

    lengths = np.asarray(
        [
            calculate_stroke_length(stroke)
            for stroke in strokes
        ],
        dtype=np.float64,
    )

    if lengths.sum() == 0:
        allocation = minimum_counts.copy()
        allocation[-1] += remaining_points
        return allocation

    fractional_allocation = (
        remaining_points * lengths / lengths.sum()
    )

    additional_counts = np.floor(
        fractional_allocation
    ).astype(np.int64)

    unallocated_points = (
        remaining_points
        - int(additional_counts.sum())
    )

    fractional_remainders = (
        fractional_allocation - additional_counts
    )

    allocation_order = np.argsort(
        -fractional_remainders,
        kind="stable",
    )

    additional_counts[
        allocation_order[:unallocated_points]
    ] += 1

    allocation = (
        minimum_counts + additional_counts
    )

    assert int(allocation.sum()) == total_points

    return allocation


def prepare_character_trajectory(
    strokes: list[NDArray[np.float64]],
    number_of_points: int = CHARACTER_POINT_COUNT,
) -> NDArray[np.float32]:
    """Normalize and resample complete character trajectories.

    Returns:
        Float32 array of shape (number_of_points, 3),
        containing normalized x, y, and stroke-end indicators.

    Coordinates are centered and uniformly scaled into
    [-1, 1], preserving the character's aspect ratio.
    """
    if not strokes:
        raise ValueError("Character has no strokes")

    coordinates = np.concatenate(
        strokes,
        axis=0,
    )

    if not np.isfinite(coordinates).all():
        raise ValueError(
            "Nonfinite character coordinates"
        )

    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)

    extent = maximum - minimum

    scale = float(extent.max())

    if scale <= 0:
        raise ValueError(
            "Character has no spatial extent"
        )

    center = (minimum + maximum) / 2

    allocations = allocate_stroke_points(
        strokes,
        number_of_points,
    )

    features = []

    for stroke, point_count in zip(
        strokes,
        allocations,
    ):
        normalized_stroke = (
            2.0 * (stroke - center) / scale
        )

        resampled = resample_stroke(
            normalized_stroke,
            int(point_count),
        )

        stroke_endings = np.zeros(
            (point_count, 1),
            dtype=np.float64,
        )

        stroke_endings[-1, 0] = 1.0

        features.append(
            np.concatenate(
                (resampled, stroke_endings),
                axis=1,
            )
        )

    trajectory = np.concatenate(
        features,
        axis=0,
    ).astype(np.float32)

    assert trajectory.shape == (
        number_of_points,
        3,
    )

    assert np.isfinite(trajectory).all()

    assert int(trajectory[:, 2].sum()) == len(strokes)

    assert trajectory[-1, 2] == 1

    return trajectory
