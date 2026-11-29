
"""Tests for reversible handwriting trajectory preprocessing.

Controlled numerical fixtures verify coordinate transformations,
normalization, stroke preservation, and sequence termination.

These fixtures are used exclusively for automated testing.
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
    calculate_relative_displacements,
    fit_normalization_parameters,
    preprocess_trajectory,
    reconstruct_trajectory
)


@pytest.fixture
def drawing() -> NDArray[np.float64]:
    """Provide a handwriting trajectory containing two strokes."""
    return np.array(
        [
            [10.0, 20.0, 0.0],
            [13.0, 24.0, 1.0],
            [20.0, 30.0, 0.0],
            [22.0, 33.0, 1.0]
        ],
        dtype=np.float64
    )


@pytest.fixture
def normalization() -> NormalizationParameters:
    """Provide a fixed normalization factor for controlled tests."""
    return NormalizationParameters(
        shared_scale=2.0
    )


def test_relative_displacements(
    drawing: NDArray[np.float64]
) -> None:
    """Convert absolute coordinates into relative movements."""
    expected_displacements = np.array([
        [0.0, 0.0],
        [3.0, 4.0],
        [7.0, 6.0],
        [2.0, 3.0]
    ])

    actual_displacements = (
        calculate_relative_displacements(drawing)
    )

    np.testing.assert_array_equal(
        actual_displacements,
        expected_displacements
    )


def test_translation_invariance(
    drawing: NDArray[np.float64]
) -> None:
    """Produce identical displacements after absolute translation."""
    translated_drawing = drawing.copy()
    translated_drawing[:, :2] += [100.0, -50.0]

    np.testing.assert_array_equal(
        calculate_relative_displacements(drawing),
        calculate_relative_displacements(
            translated_drawing
        )
    )


def test_pen_up_movement_is_preserved(
    drawing: NDArray[np.float64]
) -> None:
    """Retain movement between the ending and starting of strokes."""
    displacements = (
        calculate_relative_displacements(drawing)
    )

    np.testing.assert_array_equal(
        displacements[2],
        [7.0, 6.0]
    )


def test_fit_normalization_parameters(
    drawing: NDArray[np.float64]
) -> None:
    """Calculate the expected shared root mean square scale."""
    expected_scale = np.sqrt(
        (3**2 + 4**2 + 7**2 + 6**2 + 2**2 + 3**2)
        / 6
    )

    normalization = fit_normalization_parameters(
        [drawing]
    )

    assert normalization.shared_scale == pytest.approx(
        expected_scale
    )


def test_fit_multiple_drawings(
    drawing: NDArray[np.float64]
) -> None:
    """Accumulate normalization statistics across multiple drawings."""
    second_drawing = drawing.copy()
    second_drawing[:, :2] *= 2

    combined_displacements = np.concatenate([
        np.diff(drawing[:, :2], axis=0),
        np.diff(second_drawing[:, :2], axis=0)
    ])

    expected_scale = np.sqrt(
        np.mean(
            np.square(combined_displacements)
        )
    )

    normalization = fit_normalization_parameters(
        [drawing, second_drawing]
    )

    assert normalization.shared_scale == pytest.approx(
        expected_scale
    )


def test_normalized_root_mean_square(
    drawing: NDArray[np.float64]
) -> None:
    """Normalize actual movement values to unit RMS."""
    normalization = fit_normalization_parameters(
        [drawing]
    )

    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    movement_features = trajectory.features[1:, :2]

    normalized_rms = np.sqrt(
        np.mean(
            np.square(movement_features)
        )
    )

    assert normalized_rms == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_preprocessed_feature_shape(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Produce four model features for each pen point."""
    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    assert trajectory.features.shape == (4, 4)
    assert trajectory.features.dtype == np.float32


def test_normalized_coordinates(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Apply the same scaling factor to both coordinate axes."""
    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    expected_coordinates = np.array([
        [0.0, 0.0],
        [1.5, 2.0],
        [3.5, 3.0],
        [1.0, 1.5]
    ])

    np.testing.assert_array_equal(
        trajectory.features[:, :2],
        expected_coordinates
    )


def test_stroke_end_preservation(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Preserve the original stroke-ending indicators."""
    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    np.testing.assert_array_equal(
        trajectory.features[:, 2],
        drawing[:, 2]
    )


def test_sequence_termination(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Mark only the final pen point as sequence completion."""
    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    np.testing.assert_array_equal(
        trajectory.features[:, 3],
        [0, 0, 0, 1]
    )


def test_origin_preservation(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Retain original starting coordinates for reconstruction."""
    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    np.testing.assert_array_equal(
        trajectory.origin,
        drawing[0, :2]
    )


def test_reconstruct_original_trajectory(
    drawing: NDArray[np.float64]
) -> None:
    """Reconstruct original coordinates within numerical tolerance."""
    normalization = fit_normalization_parameters(
        [drawing]
    )

    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    reconstructed_drawing = reconstruct_trajectory(
        trajectory,
        normalization
    )

    np.testing.assert_allclose(
        reconstructed_drawing,
        drawing,
        rtol=0,
        atol=1e-5
    )


def test_reconstruct_relative_trajectory(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Reconstruct handwriting without restoring absolute translation."""
    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    reconstructed_drawing = reconstruct_trajectory(
        trajectory,
        normalization,
        restore_origin=False
    )

    expected_drawing = drawing.copy()
    expected_drawing[:, :2] -= drawing[0, :2]

    np.testing.assert_allclose(
        reconstructed_drawing,
        expected_drawing,
        rtol=0,
        atol=1e-5
    )


def test_aspect_ratio_preservation(
    drawing: NDArray[np.float64]
) -> None:
    """Preserve handwriting proportions after shared normalization."""
    normalization = fit_normalization_parameters(
        [drawing]
    )

    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    normalized_coordinates = np.cumsum(
        trajectory.features[:, :2],
        axis=0,
        dtype=np.float64
    )

    original_aspect_ratio = (
        np.ptp(drawing[:, 0])
        / np.ptp(drawing[:, 1])
    )

    normalized_aspect_ratio = (
        np.ptp(normalized_coordinates[:, 0])
        / np.ptp(normalized_coordinates[:, 1])
    )

    assert normalized_aspect_ratio == pytest.approx(
        original_aspect_ratio,
        abs=1e-6
    )


def test_source_drawing_is_preserved(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Avoid modifying the original handwriting data."""
    original_drawing = drawing.copy()

    drawing.setflags(write=False)

    preprocess_trajectory(
        drawing,
        normalization
    )

    np.testing.assert_array_equal(
        drawing,
        original_drawing
    )


@pytest.mark.parametrize(
    "invalid_scale",
    [0.0, -1.0, np.nan, np.inf, -np.inf]
)
def test_reject_invalid_normalization_scale(
    invalid_scale: float
) -> None:
    """Reject nonpositive and nonfinite normalization factors."""
    with pytest.raises(
        ValueError,
        match="finite and positive"
    ):
        NormalizationParameters(
            shared_scale=invalid_scale
        )


def test_reject_empty_training_collection() -> None:
    """Reject normalization fitting without training movements."""
    with pytest.raises(
        ValueError,
        match="No training pen movements"
    ):
        fit_normalization_parameters([])


def test_reject_zero_displacement_scale() -> None:
    """Reject a collection containing no spatial movement."""
    stationary_drawing = np.array([
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0]
    ])

    with pytest.raises(
        ValueError,
        match="finite and positive"
    ):
        fit_normalization_parameters(
            [stationary_drawing]
        )


@pytest.mark.parametrize(
    "invalid_shape",
    [(0, 3), (1, 3), (4, 2), (4, 4), (4,)]
)
def test_reject_invalid_drawing_shape(
    invalid_shape: tuple[int, ...],
    normalization: NormalizationParameters
) -> None:
    """Reject drawings with unsupported dimensions."""
    with pytest.raises(
        ValueError,
        match="Drawing must have shape"
    ):
        preprocess_trajectory(
            np.zeros(invalid_shape),
            normalization
        )


def test_reject_nonfinite_coordinates(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Reject nonfinite drawing coordinates."""
    drawing[0, 0] = np.nan

    with pytest.raises(
        ValueError,
        match="nonfinite values"
    ):
        preprocess_trajectory(
            drawing,
            normalization
        )


def test_reject_invalid_stroke_state(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Reject nonbinary stroke-ending indicators."""
    drawing[0, 2] = 0.5

    with pytest.raises(
        ValueError,
        match="invalid stroke states"
    ):
        preprocess_trajectory(
            drawing,
            normalization
        )


def test_reject_missing_final_stroke_end(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Require the last pen point to terminate a stroke."""
    drawing[-1, 2] = 0

    with pytest.raises(
        ValueError,
        match="terminate a stroke"
    ):
        preprocess_trajectory(
            drawing,
            normalization
        )


def test_reject_invalid_sequence_termination(
    drawing: NDArray[np.float64],
    normalization: NormalizationParameters
) -> None:
    """Reject a sequence containing premature termination."""
    trajectory = preprocess_trajectory(
        drawing,
        normalization
    )

    trajectory.features[0, 3] = 1

    with pytest.raises(
        ValueError,
        match="invalid sequence termination"
    ):
        reconstruct_trajectory(
            trajectory,
            normalization
        )
