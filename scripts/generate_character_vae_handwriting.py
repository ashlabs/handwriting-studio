
"""Generate handwritten text using the trained character trajectory CVAE."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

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


def main() -> None:
    """Generate and export handwritten text."""
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--text",
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--variation",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--sampling-method",
        choices=[
            "character_specific",
            "standard_normal",
        ],
        default="character_specific",
    )

    parser.add_argument(
        "--ink-color",
        default="#172554",
    )

    parser.add_argument(
        "--stroke-width",
        type=float,
        default=2.5,
    )

    parser.add_argument(
        "--device",
        default="mps",
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        required=True,
    )

    arguments = parser.parse_args()

    generation_configuration = (
        CharacterGenerationConfiguration(
            random_seed=arguments.seed,
            variation_scale=arguments.variation,
            sampling_method=arguments.sampling_method,
        )
    )

    composition_configuration = (
        CompositionConfiguration()
    )

    rendering_configuration = RenderingConfiguration(
        canvas_width=1600,
        canvas_height=400,
        ink_color=arguments.ink_color,
        stroke_width=arguments.stroke_width,
    )

    CharacterVAEGenerator.validate_text(arguments.text)

    generator = CharacterVAEGenerator(
        checkpoint_path=Path(
            "checkpoints/character_vae/best.pt"
        ),
        statistics_path=Path(
            "outputs/character_vae_sampling/latent_statistics.pt"
        ),
        device=arguments.device,
    )

    start_time = time.perf_counter()

    generated_characters = generator.generate(
        text=arguments.text,
        configuration=generation_configuration,
    )

    handwriting = compose_handwriting(
        text=arguments.text,
        generated_characters=generated_characters,
        configuration=composition_configuration,
    )

    generation_seconds = (
        time.perf_counter() - start_time
    )

    destination = arguments.output_directory

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = destination / "handwriting.png"
    svg_path = destination / "handwriting.svg"

    png_path.write_bytes(
        render_png(
            handwriting,
            rendering_configuration,
        )
    )

    svg_path.write_text(
        render_svg(
            handwriting,
            rendering_configuration,
        ),
        encoding="utf-8",
    )

    np.savez(
        destination / "trajectory.npz",
        coordinates=handwriting.coordinates,
        stroke_endings=handwriting.stroke_endings,
    )

    summary = {
        "text": arguments.text,
        "model": "character_trajectory_cvae",
        "checkpoint_epoch": generator.checkpoint_epoch,
        "generated_characters": len(generated_characters),
        "number_of_points": handwriting.number_of_points,
        "number_of_strokes": handwriting.number_of_strokes,
        "width": handwriting.width,
        "height": handwriting.height,
        "generation_seconds": generation_seconds,
        "generation_configuration": asdict(
            generation_configuration
        ),
        "composition_configuration": asdict(
            composition_configuration
        ),
        "rendering_configuration": asdict(
            rendering_configuration
        ),
    }

    (
        destination / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("=== AI HANDWRITING STUDIO ===")
    print(json.dumps(summary, indent=2))
    print("\nPNG:", png_path)
    print("SVG:", svg_path)


if __name__ == "__main__":
    main()
