"""Evaluate termination thresholds for the trained handwriting model.

Compare stroke and character completion thresholds using a fixed
model checkpoint, random seed, and development prompt suite.
"""
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import torch

from handwriting_studio.alignment_guided_generation import (
    AlignmentGenerationConfiguration,
    AlignmentGuidedHandwritingGenerator,
)
from handwriting_studio.alignment_guided_model import (
    AlignmentGuidedHandwritingModel,
)
from handwriting_studio.character_tokenizer import (
    CharacterTokenizer,
)
from handwriting_studio.generated_trajectory import (
    reconstruct_generated_handwriting,
)
from handwriting_studio.handwriting_renderer import (
    render_png,
)
from handwriting_studio.handwriting_dataset import (
    calculate_file_fingerprint,
)
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
)


CHECKPOINT_PATH = Path(
    "checkpoints/alignment_guided/"
    "best_through_epoch_100.pt"
)

OUTPUT_DIRECTORY = Path(
    "outputs/alignment_guided_inference/"
    "threshold_comparison"
)

# Configuration order:
# temperature, stroke threshold, character completion threshold.
EXPERIMENT_CONFIGURATIONS = {
    "baseline": (0.8, 0.65, 0.65),
    "B1": (0.8, 0.50, 0.65),
    "B2": (0.8, 0.75, 0.65),
    "B3": (0.8, 0.65, 0.50),
    "B4": (0.8, 0.65, 0.75),
    "B5": (0.4, 0.65, 0.50),
}

EVALUATION_PROMPTS = (
    "A",
    "a",
    "cat",
    "Hello",
    "Hello World",
    "123",
    "Apple",
    "Good Morning",
    "2026",
)

RANDOM_SEED = 42


def load_json(path: Path) -> dict:
    """Load a local JSON configuration."""
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main() -> None:
    """Compare generated handwriting at different temperatures."""
    device = torch.device("mps")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["architecture"] != (
        "alignment_guided_transformer"
    ):
        raise ValueError(
            "Incompatible checkpoint architecture"
        )

    # Verify the model, tokenizer, and normalization
    # configurations against checkpoint provenance.
    configuration_paths = (
        "configs/model_baseline.json",
        "configs/tokenizer.json",
        "configs/normalization.json",
    )

    for configuration_path in configuration_paths:
        actual_fingerprint = calculate_file_fingerprint(
            Path(configuration_path)
        )

        expected_fingerprint = checkpoint[
            "provenance"
        ][configuration_path]

        if actual_fingerprint != expected_fingerprint:
            raise ValueError(
                f"Configuration fingerprint mismatch: "
                f"{configuration_path}"
            )

    model_configuration = (
        HandwritingModelConfiguration(
            **load_json(
                Path("configs/model_baseline.json")
            )
        )
    )

    tokenizer = CharacterTokenizer(
        characters=tuple(
            load_json(
                Path("configs/tokenizer.json")
            )["characters"]
        )
    )

    normalization = NormalizationParameters(
        shared_scale=load_json(
            Path("configs/normalization.json")
        )["shared_scale"]
    )

    model = AlignmentGuidedHandwritingModel(
        model_configuration
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    generator = AlignmentGuidedHandwritingGenerator(
        model=model,
        tokenizer=tokenizer,
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )


    print("=== TERMINATION THRESHOLD COMPARISON ===")

    print(
        "Checkpoint epoch:",
        checkpoint["completed_epochs"],
    )

    print("Device:", device)
    print("Random seed:", RANDOM_SEED)

    figure, axes = plt.subplots(
        len(EVALUATION_PROMPTS),
        len(EXPERIMENT_CONFIGURATIONS),
        figsize=(
            4 * len(EXPERIMENT_CONFIGURATIONS),
            2.0 * len(EVALUATION_PROMPTS),
        ),
        squeeze=False,
    )

    records: list[dict] = []

    for column, (experiment, settings) in enumerate(
        EXPERIMENT_CONFIGURATIONS.items()
    ):
        (
            temperature,
            stroke_threshold,
            character_threshold,
        ) = settings

        configuration = AlignmentGenerationConfiguration(
            random_seed=RANDOM_SEED,
            temperature=temperature,
            stroke_end_threshold=stroke_threshold,
            character_completion_threshold=character_threshold,
            maximum_points=1024,
        )

        experiment_directory = (
            OUTPUT_DIRECTORY / experiment
        )

        experiment_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"\n{experiment} | "
            f"Temperature: {temperature} | "
            f"Stroke: {stroke_threshold} | "
            f"Character: {character_threshold}",
            flush=True,
        )

        for row, text in enumerate(EVALUATION_PROMPTS):
            result = generator.generate(
                text=text,
                configuration=configuration,
            )

            handwriting = reconstruct_generated_handwriting(
                result.generation,
                normalization,
            )

            image_path = (
                experiment_directory
                / f"sample_{row + 1:02d}.png"
            )

            image_path.write_bytes(
                render_png(handwriting)
            )

            positions = result.character_positions.tolist()

            character_durations = {
                str(position): positions.count(position)
                for position in sorted(set(positions))
            }

            record = {
                "experiment": experiment,
                "text": text,
                "completed": result.generation.completed,
                "number_of_points": (
                    result.generation.number_of_points
                ),
                "number_of_strokes": (
                    handwriting.number_of_strokes
                ),
                "expected_characters": (
                    result.expected_character_count
                ),
                "completed_characters": (
                    result.completed_character_count
                ),
                "character_durations": character_durations,
                "maximum_character_duration": max(
                    character_durations.values(),
                    default=0,
                ),
                "elapsed_seconds": (
                    result.generation.elapsed_seconds
                ),
                "generation_configuration": asdict(
                    configuration
                ),
            }

            records.append(record)

            axis = axes[row, column]

            axis.imshow(mpimg.imread(image_path))
            axis.axis("off")

            axis.set_title(
                f"{text!r} | {experiment}\n"
                f"T={temperature} | "
                f"S={stroke_threshold} | "
                f"C={character_threshold}\n"
                f"{record['completed_characters']}/"
                f"{record['expected_characters']} characters | "
                f"{record['number_of_points']} points",
                fontsize=9,
            )

            print(
                f"  {text!r}: "
                f"{record['number_of_points']} points, "
                f"{record['completed_characters']}/"
                f"{record['expected_characters']} characters",
                flush=True,
            )

    figure.tight_layout()

    comparison_path = (
        OUTPUT_DIRECTORY / "comparison.png"
    )

    figure.savefig(
        comparison_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)

    experiment_summaries = []

    for experiment, settings in (
        EXPERIMENT_CONFIGURATIONS.items()
    ):
        selected_records = [
            record
            for record in records
            if record["experiment"] == experiment
        ]

        sample_count = len(selected_records)

        completed_sequences = sum(
            record["completed"]
            for record in selected_records
        )

        summary = {
            "experiment": experiment,
            "temperature": settings[0],
            "stroke_end_threshold": settings[1],
            "character_completion_threshold": settings[2],
            "sample_count": sample_count,
            "completed_sequences": completed_sequences,
            "completion_rate": (
                completed_sequences / sample_count
            ),
            "maximum_budget_reached": sum(
                record["number_of_points"] == 1024
                for record in selected_records
            ),
            "samples_with_excessive_character_duration": sum(
                record["maximum_character_duration"] > 118
                for record in selected_records
            ),
            "mean_trajectory_points": (
                sum(
                    record["number_of_points"]
                    for record in selected_records
                )
                / sample_count
            ),
            "mean_generation_seconds": (
                sum(
                    record["elapsed_seconds"]
                    for record in selected_records
                )
                / sample_count
            ),
        }

        experiment_summaries.append(summary)

    report = {
        "experiment": "termination_threshold_comparison",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["completed_epochs"],
        "checkpoint_sha256": calculate_file_fingerprint(
            CHECKPOINT_PATH
        ),
        "random_seed": RANDOM_SEED,
        "evaluation_prompts": list(EVALUATION_PROMPTS),
        "reference_maximum_character_duration": 118,
        "experiment_summaries": experiment_summaries,
        "samples": records,
    }

    report_path = OUTPUT_DIRECTORY / "summary.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n=== THRESHOLD COMPARISON RESULTS ===")

    print(
        json.dumps(
            experiment_summaries,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nComparison:", comparison_path)
    print("Report:", report_path)




    


if __name__ == "__main__":
    main()
