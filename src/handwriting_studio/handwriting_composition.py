
"""Compose generated local character trajectories into handwriting."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from handwriting_studio.character_vae_inference import (
    CharacterVAEGenerator,
    GeneratedCharacter,
)
from handwriting_studio.generated_trajectory import (
    ReconstructedHandwriting,
)


@dataclass(frozen=True)
class CompositionConfiguration:
    """Configure character sizing and horizontal spacing."""

    capital_height: float = 100.0
    lowercase_height_ratio: float = 0.65
    character_spacing_ratio: float = 0.12
    word_spacing_ratio: float = 0.45
    minimum_width_ratio: float = 0.10

    def __post_init__(self) -> None:
        """Validate composition dimensions."""
        values = (
            self.capital_height,
            self.lowercase_height_ratio,
            self.character_spacing_ratio,
            self.word_spacing_ratio,
            self.minimum_width_ratio,
        )

        if not all(
            math.isfinite(value) and value > 0
            for value in values
        ):
            raise ValueError(
                "Composition dimensions must be finite and positive"
            )


def calculate_character_dimensions(
    character: str,
    configuration: CompositionConfiguration,
) -> tuple[float, float]:
    """Return target character height and descender depth."""
    capital_height = configuration.capital_height

    lowercase_height = (
        capital_height
        * configuration.lowercase_height_ratio
    )

    if character.isupper() or character.isdigit():
        return capital_height, 0.0

    if character in "bdhkl":
        return capital_height, 0.0

    if character in "gpqy":
        return (
            lowercase_height + 0.30 * capital_height,
            0.30 * capital_height,
        )

    if character == "j":
        return (
            1.30 * capital_height,
            0.30 * capital_height,
        )

    if character in "it":
        return 0.90 * capital_height, 0.0

    if character == "f":
        return (
            1.10 * capital_height,
            0.10 * capital_height,
        )

    return lowercase_height, 0.0


def calculate_maximum_character_width(
    character: str,
    configuration: CompositionConfiguration,
) -> float:
    """Return a reasonable upper bound for character width."""
    capital_height = configuration.capital_height

    if character in "MW":
        return 1.25 * capital_height

    if character.isupper():
        return capital_height

    if character in "mw":
        return capital_height

    return 0.85 * capital_height


def position_character(
    generated: GeneratedCharacter,
    horizontal_position: float,
    configuration: CompositionConfiguration,
) -> tuple[NDArray[np.float64], float]:
    """Scale and position a character while preserving aspect ratio.

    Coordinates use a downward-positive vertical axis.
    The writing baseline is located at y = 0.
    """
    coordinates = generated.coordinates.copy()

    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or len(coordinates) == 0
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Invalid character coordinates")

    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)

    width, height = maximum - minimum

    if height <= 1e-6:
        raise ValueError(
            f"Degenerate character geometry: {generated.character!r}"
        )

    target_height, descender_depth = (
        calculate_character_dimensions(
            generated.character,
            configuration,
        )
    )

    # Uniform scaling preserves character proportions.
    maximum_width = calculate_maximum_character_width(
        generated.character,
        configuration
    )

    height_scale = target_height / height

    width_scale = (
        maximum_width / width
        if width > 1e-6
        else height_scale
    )

    # Limit excessive character widths without distorting geometry.
    scale = min(height_scale, width_scale)

    coordinates *= scale

    coordinates[:, 0] += (
        horizontal_position
        - coordinates[:, 0].min()
    )

    coordinates[:, 1] += (
        descender_depth
        - coordinates[:, 1].max()
    )

    positioned_width = max(
        width * scale,
        configuration.minimum_width_ratio
        * configuration.capital_height,
    )

    return coordinates, positioned_width


def compose_handwriting(
    text: str,
    generated_characters: list[GeneratedCharacter],
    configuration: CompositionConfiguration = (
        CompositionConfiguration()
    ),
) -> ReconstructedHandwriting:
    """Compose generated characters into a single handwriting trajectory."""
    CharacterVAEGenerator.validate_text(text)

    expected_characters = [
        character
        for character in text
        if character != " "
    ]

    if expected_characters != [
        generated.character
        for generated in generated_characters
    ]:
        raise ValueError(
            "Generated character sequence does not match input text"
        )

    horizontal_position = 0.0

    character_spacing = (
        configuration.capital_height
        * configuration.character_spacing_ratio
    )

    word_spacing = (
        configuration.capital_height
        * configuration.word_spacing_ratio
    )

    all_coordinates = []
    all_stroke_endings = []

    character_index = 0

    for character in text:
        if character == " ":
            horizontal_position += word_spacing
            continue

        generated = generated_characters[character_index]

        positioned, width = position_character(
            generated=generated,
            horizontal_position=horizontal_position,
            configuration=configuration,
        )

        stroke_endings = generated.stroke_endings.copy()

        if stroke_endings.shape != (len(positioned),):
            raise ValueError("Invalid stroke-ending dimensions")

        stroke_endings[-1] = True

        all_coordinates.append(positioned)
        all_stroke_endings.append(stroke_endings)

        horizontal_position += width + character_spacing

        character_index += 1

    coordinates = np.concatenate(
        all_coordinates,
        axis=0,
    )

    stroke_endings = np.concatenate(
        all_stroke_endings,
        axis=0,
    ).astype(np.bool_)

    coordinates.setflags(write=False)
    stroke_endings.setflags(write=False)

    return ReconstructedHandwriting(
        text=text,
        coordinates=coordinates,
        stroke_endings=stroke_endings,
        completed=True,
    )
