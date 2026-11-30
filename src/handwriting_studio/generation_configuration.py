
"""Configuration for autoregressive handwriting generation."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationConfiguration:
    """Sampling controls and trajectory generation safeguards."""

    random_seed: int = 42

    temperature: float = 0.8

    stroke_end_threshold: float = 0.5
    sequence_end_threshold: float = 0.5

    minimum_points: int = 2
    maximum_points: int = 1024

    def __post_init__(self) -> None:
        """Validate generation settings."""
        if (
            type(self.random_seed) is not int
            or not 0 <= self.random_seed <= 2**63 - 1
        ):
            raise ValueError(
                "Random seed must be a nonnegative "
                "63-bit integer"
            )

        if (
            not math.isfinite(self.temperature)
            or not 0.1 <= self.temperature <= 2.0
        ):
            raise ValueError(
                "Temperature must be between 0.1 and 2.0"
            )

        for field_name in (
            "stroke_end_threshold",
            "sequence_end_threshold",
        ):
            value = getattr(self, field_name)

            if (
                not math.isfinite(value)
                or not 0.0 < value < 1.0
            ):
                raise ValueError(
                    f"{field_name} must be between 0 and 1"
                )

        for field_name in (
            "minimum_points",
            "maximum_points",
        ):
            value = getattr(self, field_name)

            if type(value) is not int or value < 2:
                raise ValueError(
                    f"{field_name} must be an integer "
                    "greater than or equal to 2"
                )

        if self.minimum_points > self.maximum_points:
            raise ValueError(
                "Minimum points cannot exceed maximum points"
            )
