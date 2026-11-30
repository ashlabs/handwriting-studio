
"""Generate and export handwriting from a trained model checkpoint."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from handwriting_studio.generated_trajectory import (
    reconstruct_generated_handwriting,
)
from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.handwriting_renderer import (
    export_handwriting,
)
from handwriting_studio.inference_loader import (
    load_inference_resources,
)
from handwriting_studio.rendering_configuration import (
    RenderingConfiguration,
)


def parse_arguments() -> argparse.Namespace:
    """Parse handwriting generation and export options."""
    parser = argparse.ArgumentParser(
        description="Generate AI handwriting from text."
    )

    parser.add_argument(
        "--text",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda"],
        default="mps",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--maximum-points",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--stroke-end-threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--sequence-end-threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("outputs/generated_handwriting"),
    )

    return parser.parse_args()


def main() -> None:
    """Load a model, generate handwriting, and export results."""
    arguments = parse_arguments()

    generation_configuration = GenerationConfiguration(
        **json.loads(
            Path(
                "configs/generation_baseline.json"
            ).read_text(encoding="utf-8")
        )
    )

    generation_configuration = replace(
        generation_configuration,
        random_seed=arguments.seed,
        temperature=arguments.temperature,
        maximum_points=arguments.maximum_points,
        stroke_end_threshold=arguments.stroke_end_threshold,
        sequence_end_threshold=(
            arguments.sequence_end_threshold
        ),
    )

    rendering_configuration = RenderingConfiguration()

    print("=== MODEL LOADING ===", flush=True)

    resources = load_inference_resources(
        checkpoint_path=arguments.checkpoint,
        device=arguments.device,
    )

    print("Checkpoint:", resources.checkpoint_path)
    print("Checkpoint epoch:", resources.checkpoint_epoch)
    print("Execution mode:", resources.execution_mode)
    print("Validation loss:", resources.validation_loss)

    print("\n=== GENERATION ===", flush=True)

    print("Input text:", repr(arguments.text))
    print("Seed:", generation_configuration.random_seed)
    print("Temperature:", generation_configuration.temperature)
    print(
        "Maximum points:",
        generation_configuration.maximum_points,
        flush=True,
    )

    result = resources.generator.generate(
        text=arguments.text,
        configuration=generation_configuration,
    )

    handwriting = reconstruct_generated_handwriting(
        result,
        resources.normalization,
    )

    print("Completed:", result.completed)
    print("Termination reason:", result.termination_reason)
    print("Generated points:", result.number_of_points)

    print(
        "Predicted stroke endings:",
        result.number_of_stroke_endings,
    )

    print(
        "Reconstructed strokes:",
        handwriting.number_of_strokes,
    )

    print(
        "Generation time:",
        f"{result.elapsed_seconds:.3f} seconds",
    )

    print(
        "Points per second:",
        f"{result.points_per_second:.2f}",
    )

    output_directory = arguments.output_directory

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    svg_path = output_directory / "handwriting.svg"
    png_path = output_directory / "handwriting.png"

    export_handwriting(
        handwriting,
        svg_path,
        rendering_configuration,
    )

    export_handwriting(
        handwriting,
        png_path,
        rendering_configuration,
    )

    # Preserve the original generated features for reproducibility
    # and quantitative generation evaluation.
    np.save(
        output_directory / "trajectory_features.npy",
        result.trajectory_features.numpy(),
        allow_pickle=False,
    )

    summary = {
        "text": result.text,
        "checkpoint": str(resources.checkpoint_path),
        "checkpoint_epoch": resources.checkpoint_epoch,
        "checkpoint_validation_loss": (
            resources.validation_loss
        ),
        "checkpoint_execution_mode": (
            resources.execution_mode
        ),
        "device": arguments.device,
        "completed": result.completed,
        "termination_reason": result.termination_reason,
        "number_of_points": result.number_of_points,
        "number_of_strokes": handwriting.number_of_strokes,
        "width": handwriting.width,
        "height": handwriting.height,
        "elapsed_seconds": result.elapsed_seconds,
        "points_per_second": result.points_per_second,
        "generation_configuration": asdict(
            generation_configuration
        ),
        "rendering_configuration": asdict(
            rendering_configuration
        ),
    }

    report_path = output_directory / "summary.json"

    report_path.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    checks = {
        "finite_generated_features": (
            torch.isfinite(
                result.trajectory_features
            ).all().item()
        ),
        "valid_trajectory_shape": (
            result.trajectory_features.shape
            == (result.number_of_points, 4)
        ),
        "generation_length_within_bounds": (
            generation_configuration.minimum_points
            <= result.number_of_points
            <= generation_configuration.maximum_points
        ),
        "finite_reconstructed_coordinates": (
            np.isfinite(handwriting.coordinates).all()
        ),
        "svg_export_created": (
            svg_path.is_file()
            and svg_path.stat().st_size > 0
        ),
        "png_export_created": (
            png_path.is_file()
            and png_path.stat().st_size > 0
        ),
        "trajectory_features_saved": (
            output_directory / "trajectory_features.npy"
        ).is_file(),
        "generation_report_saved": report_path.is_file(),
    }

    print("\n=== ACCEPTANCE CHECKS ===")

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    assert all(checks.values())

    print("\n=== RESULT ===")

    print(
        "Acceptance checks:",
        f"{sum(checks.values())}/{len(checks)}",
    )

    print("End-to-end generation pipeline: PASS")
    print("Output directory:", output_directory)


if __name__ == "__main__":
    main()
