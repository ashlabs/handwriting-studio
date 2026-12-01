
"""Application service for AI Handwriting Studio."""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from handwriting_studio.character_vae_inference import (
    CharacterGenerationConfiguration,
    CharacterVAEGenerator,
)
from handwriting_studio.handwriting_composition import (
    CompositionConfiguration,
    compose_handwriting,
)
from handwriting_studio.handwriting_renderer import (
    render_png,
    render_svg,
)
from handwriting_studio.rendering_configuration import (
    RenderingConfiguration,
)


@dataclass(frozen=True)
class HandwritingRequest:
    """Represent a user request for handwritten text."""

    text: str
    random_seed: int = 42
    variation_scale: float = 0.5
    ink_color: str = "#172554"
    stroke_width: float = 2.5


@dataclass(frozen=True)
class HandwritingResponse:
    """Represent generated handwriting and export artifacts."""

    png_path: Path
    svg_path: Path
    random_seed: int
    character_count: int
    trajectory_point_count: int
    stroke_count: int
    generation_seconds: float


class HandwritingApplicationService:
    """Generate handwritten text using a reusable trained model."""

    def __init__(
        self,
        checkpoint_path: Path,
        statistics_path: Path,
        output_directory: Path,
        device: str = "mps",
    ) -> None:
        """Initialize model resources once for repeated generation."""
        self.generator = CharacterVAEGenerator(
            checkpoint_path=checkpoint_path,
            statistics_path=statistics_path,
            device=device,
        )

        self.output_directory = output_directory

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    def generate(
        self,
        request: HandwritingRequest,
    ) -> HandwritingResponse:
        """Generate, compose, and export handwritten text."""
        self.generator.validate_text(request.text)

        if not (
            math.isfinite(request.stroke_width)
            and 1.0 <= request.stroke_width <= 5.0
        ):
            raise ValueError(
                "Stroke width must be between 1 and 5 pixels."
            )

        generation_configuration = (
            CharacterGenerationConfiguration(
                random_seed=request.random_seed,
                variation_scale=request.variation_scale,
                sampling_method="character_specific",
            )
        )

        composition_configuration = (
            CompositionConfiguration()
        )

        rendering_configuration = (
            RenderingConfiguration(
                canvas_width=1600,
                canvas_height=400,
                ink_color=request.ink_color,
                stroke_width=request.stroke_width,
            )
        )

        start_time = time.perf_counter()

        characters = self.generator.generate(
            text=request.text,
            configuration=generation_configuration,
        )

        handwriting = compose_handwriting(
            text=request.text,
            generated_characters=characters,
            configuration=composition_configuration,
        )

        generation_seconds = (
            time.perf_counter() - start_time
        )

        png_content = render_png(
            handwriting,
            rendering_configuration,
        )

        svg_content = render_svg(
            handwriting,
            rendering_configuration,
        )

        # Use a separate directory for each generation request.
        destination = (
            self.output_directory / uuid4().hex
        )

        destination.mkdir(
            parents=True,
            exist_ok=False,
        )

        png_path = destination / "handwriting.png"
        svg_path = destination / "handwriting.svg"

        png_path.write_bytes(png_content)

        svg_path.write_text(
            svg_content,
            encoding="utf-8",
        )

        return HandwritingResponse(
            png_path=png_path,
            svg_path=svg_path,
            random_seed=request.random_seed,
            character_count=len(characters),
            trajectory_point_count=(
                handwriting.number_of_points
            ),
            stroke_count=handwriting.number_of_strokes,
            generation_seconds=generation_seconds,
        )
