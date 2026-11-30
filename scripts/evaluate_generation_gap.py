
"""Compare teacher-forced trajectory predictions with free generation.

Teacher-forced movement predictions are anchored to ground-truth
previous positions to isolate local coordinate prediction errors.
Autoregressive generation receives only the input text.
"""

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from handwriting_studio.data_pipeline import create_data_loader
from handwriting_studio.generated_trajectory import (
    reconstruct_generated_handwriting,
    split_handwriting_strokes,
)
from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.generation_engine import GenerationResult
from handwriting_studio.inference_loader import (
    load_inference_resources,
)


NUMBER_OF_SAMPLES = 6
RANDOM_SEED = 42

OUTPUT_DIRECTORY = Path(
    "outputs/generation_gap_diagnostics"
)


def draw_strokes(
    axis: plt.Axes,
    strokes: tuple[np.ndarray, ...],
) -> None:
    """Draw absolute handwriting strokes using screen coordinates."""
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
                linewidth=1.3,
            )

    axis.set_aspect("equal")
    axis.invert_yaxis()
    axis.axis("off")


@torch.no_grad()
def main() -> None:
    """Evaluate local prediction quality and free generation."""
    resources = load_inference_resources(
        checkpoint_path=Path(
            "checkpoints/baseline/best.pt"
        ),
        device="mps",
    )

    model = resources.generator.model
    tokenizer = resources.generator.tokenizer
    normalization = resources.normalization

    device = resources.generator.device

    dataset = create_data_loader(
        "validation"
    ).dataset

    random_generator = random.Random(RANDOM_SEED)

    selected_indices = random_generator.sample(
        range(len(dataset)),
        NUMBER_OF_SAMPLES,
    )

    generation_configuration = GenerationConfiguration(
        random_seed=RANDOM_SEED,
        temperature=0.8,
        stroke_end_threshold=0.8,
        sequence_end_threshold=0.5,
        maximum_points=1024,
    )

    figure, axes = plt.subplots(
        NUMBER_OF_SAMPLES,
        3,
        figsize=(18, 3 * NUMBER_OF_SAMPLES),
        squeeze=False,
    )

    records = []

    for row_index, sample_index in enumerate(
        selected_indices
    ):
        sample = dataset[sample_index]

        text = tokenizer.decode(
            sample.text_tokens.tolist()
        )

        features = sample.trajectory_features

        number_of_points = features.shape[0]

        reference = GenerationResult(
            text=text,
            trajectory_features=features,
            configuration=generation_configuration,
            termination_reason="sequence_end",
            elapsed_seconds=1.0,
        )

        ground_truth = reconstruct_generated_handwriting(
            reference,
            normalization,
        )

        # Construct the same shifted decoder inputs used
        # during teacher-forced training.
        decoder_inputs = torch.zeros(
            1,
            number_of_points,
            5,
            dtype=torch.float32,
            device=device,
        )

        decoder_inputs[0, 0, 4] = 1.0

        decoder_inputs[0, 1:, :4] = (
            features[:-1].to(device)
        )

        text_tokens = (
            sample.text_tokens
            .unsqueeze(0)
            .to(device)
        )

        text_padding_mask = torch.zeros_like(
            text_tokens,
            dtype=torch.bool,
        )

        trajectory_padding_mask = torch.zeros(
            1,
            number_of_points,
            dtype=torch.bool,
            device=device,
        )

        distribution = model(
            text_tokens=text_tokens,
            decoder_inputs=decoder_inputs,
            text_padding_mask=text_padding_mask,
            trajectory_padding_mask=trajectory_padding_mask,
        )

        # Use the highest-weight Gaussian component mean
        # as a deterministic local movement estimate.
        component_indices = (
            distribution.mixture_logits
            .argmax(dim=-1)
        )

        predicted_displacements = (
            distribution.coordinate_means.gather(
                dim=2,
                index=component_indices[
                    ..., None, None
                ].expand(-1, -1, 1, 2),
            )
            .squeeze(2)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        actual_displacements = (
            features[:, :2].numpy()
        )

        coordinate_errors = np.linalg.norm(
            predicted_displacements[1:]
            - actual_displacements[1:],
            axis=1,
        )

        # Convert predicted movements to original coordinate
        # scale and anchor them to actual previous positions.
        predicted_endpoints = (
            ground_truth.coordinates[:-1]
            + predicted_displacements[1:].astype(
                np.float64
            )
            * normalization.shared_scale
        )

        actual_stroke_endings = (
            ground_truth.stroke_endings
        )

        predicted_stroke_endings = (
            distribution.stroke_end_probabilities[0]
            .cpu()
            .numpy()
            >= generation_configuration.stroke_end_threshold
        )

        # Column A: original reference handwriting.
        reference_axis = axes[row_index, 0]

        draw_strokes(
            reference_axis,
            split_handwriting_strokes(ground_truth),
        )

        reference_axis.set_title(
            f"Ground truth | {text!r}",
            fontsize=10,
        )

        # Column B: teacher-forced local movement predictions.
        # The reference geometry is included as a faint guide.
        prediction_axis = axes[row_index, 1]

        for stroke in split_handwriting_strokes(
            ground_truth
        ):
            prediction_axis.plot(
                stroke[:, 0],
                stroke[:, 1],
                color="gray",
                alpha=0.25,
                linewidth=1.2,
            )

        for point_index in range(
            1,
            number_of_points,
        ):
            # Use ground-truth stroke boundaries here to
            # isolate coordinate prediction quality.
            if actual_stroke_endings[point_index - 1]:
                continue

            start = ground_truth.coordinates[
                point_index - 1
            ]

            endpoint = predicted_endpoints[
                point_index - 1
            ]

            prediction_axis.plot(
                [start[0], endpoint[0]],
                [start[1], endpoint[1]],
                color="navy",
                linewidth=1.1,
            )

        prediction_axis.set_aspect("equal")
        prediction_axis.invert_yaxis()
        prediction_axis.axis("off")

        prediction_axis.set_title(
            "Teacher-forced local predictions",
            fontsize=10,
        )

        # Column C: independent autoregressive generation.
        generated_result = resources.generator.generate(
            text=text,
            configuration=generation_configuration,
        )

        generated_handwriting = (
            reconstruct_generated_handwriting(
                generated_result,
                normalization,
            )
        )

        generation_axis = axes[row_index, 2]

        draw_strokes(
            generation_axis,
            split_handwriting_strokes(
                generated_handwriting
            ),
        )

        generation_axis.set_title(
            "Autoregressive | "
            f"{generated_result.number_of_points} points | "
            f"Completed: {generated_result.completed}",
            fontsize=10,
        )

        record = {
            "sample_index": sample_index,
            "text": text,
            "reference_points": number_of_points,
            "reference_strokes": (
                ground_truth.number_of_strokes
            ),
            "teacher_forced_mean_displacement_error": (
                float(coordinate_errors.mean())
            ),
            "teacher_forced_median_displacement_error": (
                float(np.median(coordinate_errors))
            ),
            "teacher_forced_predicted_stroke_endings": (
                int(predicted_stroke_endings.sum())
            ),
            "generated_points": (
                generated_result.number_of_points
            ),
            "generated_strokes": (
                generated_handwriting.number_of_strokes
            ),
            "generated_completed": (
                generated_result.completed
            ),
        }

        records.append(record)

        print(json.dumps(
            record,
            indent=2,
            allow_nan=False,
        ))

    figure.suptitle(
        "Ground truth versus teacher-forced and "
        "autoregressive predictions",
        fontsize=14,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.98)
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        OUTPUT_DIRECTORY / "comparison.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)

    summary = {
        "experiment": "generation_gap_diagnostic",
        "checkpoint_epoch": resources.checkpoint_epoch,
        "sample_count": NUMBER_OF_SAMPLES,
        "random_seed": RANDOM_SEED,
        "samples": records,
    }

    (OUTPUT_DIRECTORY / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\nDiagnostic outputs:", OUTPUT_DIRECTORY)


if __name__ == "__main__":
    main()
