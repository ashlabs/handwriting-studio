
"""Evaluate sampling temperature for the trained handwriting model.

Compare generation quality while holding the model checkpoint,
random seed, input text, and termination thresholds constant.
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
    "temperature_comparison"
)

TEMPERATURES = (0.8, 0.6, 0.4, 0.2, 0.1)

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

    print("=== TEMPERATURE COMPARISON ===")

    print(
        "Checkpoint epoch:",
        checkpoint["completed_epochs"],
    )

    print("Device:", device)
    print("Random seed:", RANDOM_SEED)

    figure, axes = plt.subplots(
        len(EVALUATION_PROMPTS),
        len(TEMPERATURES),
        figsize=(
            4 * len(TEMPERATURES),
            2.0 * len(EVALUATION_PROMPTS),
        ),
        squeeze=False,
    )

    records: list[dict] = []

    for column, temperature in enumerate(TEMPERATURES):
        configuration = AlignmentGenerationConfiguration(
            random_seed=RANDOM_SEED,
            temperature=temperature,
            stroke_end_threshold=0.65,
            character_completion_threshold=0.65,
            maximum_points=1024,
        )

        temperature_directory = (
            OUTPUT_DIRECTORY
            / f"temperature_{temperature:.1f}"
        )

        temperature_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"\nTemperature: {temperature}",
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
                temperature_directory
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
                "text": text,
                "temperature": temperature,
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
                "elapsed_seconds": (
                    result.generation.elapsed_seconds
                ),
                "generation_configuration": asdict(
                    configuration
                ),
            }

            records.append(record)

            axis = axes[row, column]

            axis.imshow(
                mpimg.imread(image_path)
            )

            axis.axis("off")

            axis.set_title(
                f"{text!r} | "
                f"T={temperature} | "
                f"{record['completed_characters']}/"
                f"{record['expected_characters']}",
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

    temperature_summaries = []

    for temperature in TEMPERATURES:
        selected_records = [
            record
            for record in records
            if record["temperature"] == temperature
        ]

        summary = {
            "temperature": temperature,
            "sample_count": len(selected_records),
            "completed_sequences": sum(
                record["completed"]
                for record in selected_records
            ),
            "mean_trajectory_points": (
                sum(
                    record["number_of_points"]
                    for record in selected_records
                )
                / len(selected_records)
            ),
            "mean_generation_seconds": (
                sum(
                    record["elapsed_seconds"]
                    for record in selected_records
                )
                / len(selected_records)
            ),
        }

        temperature_summaries.append(summary)

    report = {
        "experiment": "sampling_temperature_comparison",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["completed_epochs"],
        "checkpoint_sha256": calculate_file_fingerprint(
            CHECKPOINT_PATH
        ),
        "random_seed": RANDOM_SEED,
        "evaluation_prompts": list(EVALUATION_PROMPTS),
        "temperature_summaries": temperature_summaries,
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

    print("\n=== TEMPERATURE COMPARISON RESULTS ===")

    print(
        json.dumps(
            temperature_summaries,
            indent=2,
        )
    )

    print("\nComparison:", comparison_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
