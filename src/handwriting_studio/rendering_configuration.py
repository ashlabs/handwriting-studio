"""Rendering settings for generated handwriting."""

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RenderingConfiguration:
    """Visual settings shared by handwriting export formats."""

    canvas_width: int = 1200
    canvas_height: int = 400

    ink_color: str = "#172554"
    background_color: str = "#FFFFFF"

    stroke_width: float = 2.5
    margin: float = 24.0

    def __post_init__(self) -> None:
        """Validate rendering dimensions, colors, and spacing."""
        for field_name in (
            "canvas_width",
            "canvas_height",
        ):
            value = getattr(self, field_name)

            if type(value) is not int or not 100 <= value <= 4096:
                raise ValueError(
                    f"{field_name} must be between 100 and 4096"
                )

        for field_name in (
            "ink_color",
            "background_color",
        ):
            value = getattr(self, field_name)

            if (
                not isinstance(value, str)
                or re.fullmatch(
                    r"#[0-9a-fA-F]{6}",
                    value,
                ) is None
            ):
                raise ValueError(
                    f"{field_name} must be a hexadecimal RGB color"
                )

        if (
            not math.isfinite(self.stroke_width)
            or not 0.5 <= self.stroke_width <= 20
        ):
            raise ValueError(
                "Stroke width must be between 0.5 and 20"
            )

        if (
            not math.isfinite(self.margin)
            or self.margin < self.stroke_width / 2
        ):
            raise ValueError(
                "Margin must accommodate the rendered stroke width"
            )

        if (
            self.canvas_width <= 2 * self.margin
            or self.canvas_height <= 2 * self.margin + 24
        ):
            raise ValueError(
                "Canvas dimensions cannot accommodate the margins"
            )