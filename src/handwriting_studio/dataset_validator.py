
"""Validate numerical and semantic properties of handwriting records.

Validation identifies records unsuitable for downstream preprocessing
and model training. Source arrays are not modified during validation.
"""

from dataclasses import dataclass

import numpy as np

from handwriting_studio.dataset_decoder import HandwritingRecord


@dataclass(frozen=True)
class ValidationResult:
    """Result of handwriting record validation.

    Attributes:
        issues: Unique validation issue identifiers.
    """

    issues: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        """Indicate whether the record satisfies all validation rules."""
        return not self.issues


def validate_handwriting_record(
    record: HandwritingRecord,
) -> ValidationResult:
    """Validate a decoded handwriting record.

    Validation covers structural consistency, numerical values,
    stroke boundaries, character alignment, and spatial extent.

    Args:
        record: Decoded handwriting text, drawing, and alignment.

    Returns:
        ValidationResult containing detected validation issues.
        An empty issue collection indicates a valid record.
    """
    issues: set[str] = set()

    text = record.text
    drawing = record.drawing
    alignment = record.alignment

    # Verify structural consistency before accessing array elements.
    if not text:
        issues.add("empty_text")

    if (
        drawing.ndim != 2
        or drawing.shape[1] != 3
        or drawing.shape[0] == 0
    ):
        issues.add("invalid_drawing_shape")

    if (
        alignment.ndim != 2
        or alignment.shape != (
            drawing.shape[0] if drawing.ndim > 0 else 0,
            len(text)
        )
    ):
        issues.add("invalid_alignment_shape")

    if issues:
        return ValidationResult(tuple(sorted(issues)))

    # Validate numerical coordinate and alignment values.
    drawing_is_finite = bool(np.isfinite(drawing).all())
    alignment_is_finite = bool(np.isfinite(alignment).all())

    if not drawing_is_finite:
        issues.add("nonfinite_drawing")

    if not alignment_is_finite:
        issues.add("nonfinite_alignment")

    # The third drawing column indicates the end of a pen stroke.
    pen_states = drawing[:, 2]

    if not np.isin(pen_states, [0, 1]).all():
        issues.add("invalid_pen_state")

    if pen_states[-1] != 1:
        issues.add("missing_final_stroke_end")

    # Each alignment row must identify exactly one target character.
    if not np.isin(alignment, [0, 1]).all():
        issues.add("nonbinary_alignment")

    if alignment_is_finite:
        alignment_row_totals = alignment.sum(axis=1)

        if not np.allclose(alignment_row_totals, 1):
            issues.add("invalid_alignment_rows")

        # Whitespace characters may legitimately have no pen points.
        character_point_counts = alignment.sum(axis=0)

        for character, point_count in zip(
            text,
            character_point_counts,
        ):
            if not character.isspace() and point_count == 0:
                issues.add("unaligned_nonspace_character")

    # Reject trajectories without measurable horizontal or
    # vertical spatial extent.
    if drawing_is_finite:
        if np.ptp(drawing[:, 0]) <= 0:
            issues.add("zero_width")

        if np.ptp(drawing[:, 1]) <= 0:
            issues.add("zero_height")

    return ValidationResult(tuple(sorted(issues)))
