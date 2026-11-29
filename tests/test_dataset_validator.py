
"""Tests for numerical and semantic handwriting record validation."""

import numpy as np
import pytest

from handwriting_studio.dataset_decoder import HandwritingRecord
from handwriting_studio.dataset_validator import (
    ValidationResult,
    validate_handwriting_record
)


@pytest.fixture
def valid_record() -> HandwritingRecord:
    """Provide a controlled handwriting record for validation tests."""
    drawing = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 0.0],
            [3.0, 2.0, 1.0]
        ],
        dtype=np.float64
    )

    alignment = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0]
        ],
        dtype=np.float64
    )

    return HandwritingRecord(
        text="ab",
        drawing=drawing,
        alignment=alignment
    )


def test_valid_record(
    valid_record: HandwritingRecord
) -> None:
    """Accept a record satisfying all validation rules."""
    result = validate_handwriting_record(valid_record)

    assert isinstance(result, ValidationResult)
    assert result.is_valid
    assert result.issues == ()


def test_empty_text(
    valid_record: HandwritingRecord
) -> None:
    """Reject records without target text."""
    record = HandwritingRecord(
        text="",
        drawing=valid_record.drawing,
        alignment=valid_record.alignment
    )

    result = validate_handwriting_record(record)

    assert not result.is_valid
    assert "empty_text" in result.issues


@pytest.mark.parametrize(
    "drawing_shape",
    [(0, 3), (4, 2), (4, 4), (4,)],
)
def test_invalid_drawing_shape(
    valid_record: HandwritingRecord,
    drawing_shape: tuple[int, ...]
) -> None:
    """Reject empty or incorrectly shaped trajectory arrays."""
    record = HandwritingRecord(
        text=valid_record.text,
        drawing=np.zeros(drawing_shape),
        alignment=valid_record.alignment
    )

    result = validate_handwriting_record(record)

    assert not result.is_valid
    assert "invalid_drawing_shape" in result.issues


def test_invalid_alignment_shape(
    valid_record: HandwritingRecord
) -> None:
    """Reject alignment dimensions inconsistent with text and drawing."""
    record = HandwritingRecord(
        text=valid_record.text,
        drawing=valid_record.drawing,
        alignment=np.zeros((4, 3))
    )

    result = validate_handwriting_record(record)

    assert "invalid_alignment_shape" in result.issues


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_nonfinite_drawing(
    valid_record: HandwritingRecord,
    invalid_value: float
) -> None:
    """Reject nonfinite trajectory coordinates."""
    drawing = valid_record.drawing.copy()
    drawing[0, 0] = invalid_value

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=drawing,
        alignment=valid_record.alignment
    )

    result = validate_handwriting_record(record)

    assert "nonfinite_drawing" in result.issues


def test_nonfinite_alignment(
    valid_record: HandwritingRecord
) -> None:
    """Reject nonfinite character alignment values."""
    alignment = valid_record.alignment.copy()
    alignment[0, 0] = np.nan

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=valid_record.drawing,
        alignment=alignment
    )

    result = validate_handwriting_record(record)

    assert "nonfinite_alignment" in result.issues


def test_invalid_pen_state(
    valid_record: HandwritingRecord
) -> None:
    """Reject nonbinary pen-state values."""
    drawing = valid_record.drawing.copy()
    drawing[0, 2] = 0.5

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=drawing,
        alignment=valid_record.alignment
    )

    result = validate_handwriting_record(record)

    assert "invalid_pen_state" in result.issues


def test_missing_final_stroke_end(
    valid_record: HandwritingRecord
) -> None:
    """Require the final trajectory point to terminate a stroke."""
    drawing = valid_record.drawing.copy()
    drawing[-1, 2] = 0

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=drawing,
        alignment=valid_record.alignment
    )

    result = validate_handwriting_record(record)

    assert "missing_final_stroke_end" in result.issues


def test_nonbinary_alignment(
    valid_record: HandwritingRecord
) -> None:
    """Reject fractional character alignment values."""
    alignment = valid_record.alignment.copy()
    alignment[0] = [0.5, 0.5]

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=valid_record.drawing,
        alignment=alignment
    )

    result = validate_handwriting_record(record)

    assert "nonbinary_alignment" in result.issues


@pytest.mark.parametrize(
    "alignment_row",
    [[0.0, 0.0], [1.0, 1.0]]
)
def test_invalid_alignment_rows(
    valid_record: HandwritingRecord,
    alignment_row: list[float]
) -> None:
    """Reject points assigned to zero or multiple characters."""
    alignment = valid_record.alignment.copy()
    alignment[0] = alignment_row

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=valid_record.drawing,
        alignment=alignment
    )

    result = validate_handwriting_record(record)

    assert "invalid_alignment_rows" in result.issues


def test_unaligned_nonspace_character(
    valid_record: HandwritingRecord
) -> None:
    """Reject non-whitespace characters without aligned points."""
    alignment = np.zeros((4, 2), dtype=np.float64)
    alignment[:, 0] = 1

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=valid_record.drawing,
        alignment=alignment
    )

    result = validate_handwriting_record(record)

    assert "unaligned_nonspace_character" in result.issues


def test_unaligned_whitespace_is_allowed(
    valid_record: HandwritingRecord
) -> None:
    """Allow whitespace without corresponding pen points."""
    alignment = np.zeros((4, 3), dtype=np.float64)
    alignment[:, 0] = valid_record.alignment[:, 0]
    alignment[:, 2] = valid_record.alignment[:, 1]

    record = HandwritingRecord(
        text="a b",
        drawing=valid_record.drawing,
        alignment=alignment
    )

    result = validate_handwriting_record(record)

    assert result.is_valid


@pytest.mark.parametrize(
    ("coordinate_column", "expected_issue"),
    [
        (0, "zero_width"),
        (1, "zero_height")
    ]
)
def test_zero_spatial_extent(
    valid_record: HandwritingRecord,
    coordinate_column: int,
    expected_issue: str
) -> None:
    """Reject trajectories without positive spatial extent."""
    drawing = valid_record.drawing.copy()
    drawing[:, coordinate_column] = 0

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=drawing,
        alignment=valid_record.alignment
    )

    result = validate_handwriting_record(record)

    assert expected_issue in result.issues


def test_validation_does_not_modify_record(
    valid_record: HandwritingRecord
) -> None:
    """Ensure validation preserves the original numerical arrays."""
    original_drawing = valid_record.drawing.copy()
    original_alignment = valid_record.alignment.copy()

    validate_handwriting_record(valid_record)

    np.testing.assert_array_equal(
        valid_record.drawing,
        original_drawing
    )

    np.testing.assert_array_equal(
        valid_record.alignment,
        original_alignment
    )


def test_validation_results_are_deterministic(
    valid_record: HandwritingRecord
) -> None:
    """Return unique and consistently ordered issue identifiers."""
    drawing = valid_record.drawing.copy()
    drawing[:, 0] = 0
    drawing[:, 1] = 0
    drawing[-1, 2] = 0

    record = HandwritingRecord(
        text=valid_record.text,
        drawing=drawing,
        alignment=valid_record.alignment
    )

    result = validate_handwriting_record(record)

    assert result.issues == (
        "missing_final_stroke_end",
        "zero_height",
        "zero_width"
    )
