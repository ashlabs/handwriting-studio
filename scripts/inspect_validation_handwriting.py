
"""Inspect ground-truth handwriting from the model-ready validation data.

Reconstructs normalized trajectories and visualizes their original
stroke geometry without model prediction or trajectory modification.
"""

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from handwriting_studio.character_tokenizer import CharacterTokenizer
from handwriting_studio.data_pipeline import create_data_loader
from handwriting_studio.generated_trajectory import (
    reconstruct_generated_handwriting,
    split_handwriting_strokes,
)
from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.generation_engine import GenerationResult
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
)


RANDOM_SEED = 42
NUMBER_OF_SAMPLES = 8

OUTPUT_DIRECTORY = Path(
    "outputs/validation_handwriting_inspection"
)


def main() -> None:
    """Reconstruct and inspect representative validation samples."""
    tokenizer_configuration = json.loads(
        Path("configs/tokenizer.json").read_text(
            encoding="utf-8"
        )
    )

    normalization_configuration = json.loads(
        Path("configs/normalization.json").read_text(
            encoding="utf-8"
        )
    )

    tokenizer = CharacterTokenizer(
        characters=tuple(
            tokenizer_configuration["characters"]
        )
    )

    normalization = NormalizationParameters(
        shared_scale=normalization_configuration[
            "shared_scale"
        ]
    )

    pipeline = create_data_loader("validation")

    dataset = pipeline.dataset

    manifest = json.loads(
        Path(
            "data/processed/partitions/validation.json"
        ).read_text(encoding="utf-8")
    )

    random_generator = random.Random(RANDOM_SEED)

    selected_indices = random_generator.sample(
        range(len(dataset)),
        NUMBER_OF_SAMPLES,
    )

    figure, axes = plt.subplots(
        NUMBER_OF_SAMPLES,
        2,
        figsize=(16, 2.5 * NUMBER_OF_SAMPLES),
        squeeze=False,
    )

    records = []

    print("=== GROUND-TRUTH HANDWRITING ===")

    for row_index, sample_index in enumerate(
        selected_indices
    ):
        sample = dataset[sample_index]

        text = tokenizer.decode(
            sample.text_tokens.tolist()
        )

        assert text == manifest[sample_index]["text"]

        # Adapt the ground-truth trajectory to the shared
        # reconstruction interface. No generation is performed.
        reference = GenerationResult(
            text=text,
            trajectory_features=sample.trajectory_features,
            configuration=GenerationConfiguration(),
            termination_reason="sequence_end",
            elapsed_seconds=1.0,
        )

        handwriting = reconstruct_generated_handwriting(
            reference,
            normalization,
        )

        strokes = split_handwriting_strokes(
            handwriting
        )

        for column_index, orientation in enumerate(
            ("Screen coordinates", "Cartesian coordinates")
        ):
            axis = axes[row_index, column_index]

            for stroke in strokes:
                if len(stroke) == 1:
                    axis.scatter(
                        stroke[:, 0],
                        stroke[:, 1],
                        s=5,
                        color="navy",
                    )
                else:
                    axis.plot(
                        stroke[:, 0],
                        stroke[:, 1],
                        color="navy",
                        linewidth=1.5,
                        solid_capstyle="round",
                    )

            axis.set_aspect("equal")

            if column_index == 0:
                axis.invert_yaxis()

            axis.set_title(
                f"{orientation} | {text!r}",
                fontsize=10,
            )

            axis.axis("off")

        record = {
            "sample_index": sample_index,
            "text": text,
            "number_of_characters": len(text),
            "number_of_points": handwriting.number_of_points,
            "number_of_strokes": handwriting.number_of_strokes,
            "points_per_stroke": (
                handwriting.number_of_points
                / handwriting.number_of_strokes
            ),
            "width": handwriting.width,
            "height": handwriting.height,
            "width_to_height_ratio": (
                handwriting.width / handwriting.height
                if handwriting.height > 0
                else None
            ),
        }

        records.append(record)

        print(
            f"\nSample {sample_index}: {text!r}"
        )

        print(
            "Points:",
            record["number_of_points"],
        )

        print(
            "Strokes:",
            record["number_of_strokes"],
        )

        print(
            "Points per stroke:",
            round(record["points_per_stroke"], 2),
        )

        print(
            "Width-to-height ratio:",
            record["width_to_height_ratio"],
        )

    figure.suptitle(
        "BRUSH validation references — Ground-truth trajectories",
        fontsize=14,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.98)
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_path = (
        OUTPUT_DIRECTORY / "orientation_comparison.png"
    )

    figure.savefig(
        image_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)

    summary = {
        "source": "ground_truth_validation",
        "random_seed": RANDOM_SEED,
        "number_of_samples": NUMBER_OF_SAMPLES,
        "samples": records,
        "mean_points_per_stroke": float(
            np.mean([
                record["points_per_stroke"]
                for record in records
            ])
        ),
        "mean_points_per_character": float(
            np.mean([
                record["number_of_points"]
                / record["number_of_characters"]
                for record in records
            ])
        ),
    }

    summary_path = OUTPUT_DIRECTORY / "summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n=== REFERENCE STATISTICS ===")

    print(
        "Mean points per stroke:",
        summary["mean_points_per_stroke"],
    )

    print(
        "Mean points per character:",
        summary["mean_points_per_character"],
    )

    print("\nInspection image:", image_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
