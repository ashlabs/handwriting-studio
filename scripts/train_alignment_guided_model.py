
"""Train and visually evaluate the alignment-guided handwriting model."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from handwriting_studio.alignment_data_pipeline import (
    create_alignment_data_loader,
)
from handwriting_studio.alignment_guided_generation import (
    AlignmentGenerationConfiguration,
    AlignmentGuidedHandwritingGenerator,
)
from handwriting_studio.alignment_guided_loss import (
    AlignmentGuidedLoss,
    CharacterCompletionLossConfiguration,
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
from handwriting_studio.handwriting_dataset import (
    calculate_file_fingerprint,
)
from handwriting_studio.handwriting_renderer import (
    render_png,
    render_svg,
)
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)
from handwriting_studio.training_metrics import (
    BinaryClassificationMetrics,
)
from handwriting_studio.trajectory_loss import (
    TrajectoryLossConfiguration,
)
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
)
from handwriting_studio.checkpoint_management import (
    atomic_save,
    capture_random_states,
    restore_random_states,
)


CONFIGURATION_PATH = Path(
    "configs/training_alignment_guided.json"
)


def load_json(path: Path) -> dict:
    """Load a local JSON configuration or report."""
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(
    destination: Path,
    content: dict,
) -> None:
    """Persist a structured experimental report."""
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = destination.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(
            content,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(destination)


def synchronize_device(
    device: torch.device,
) -> None:
    """Synchronize accelerator operations for elapsed-time measurement."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def execute_epoch(
    model: AlignmentGuidedHandwritingModel,
    loss_function: AlignmentGuidedLoss,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    configuration: dict,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """Execute one complete training or validation epoch."""
    training = optimizer is not None

    mode = "training" if training else "validation"

    model.train(training)

    loader.batch_sampler.set_epoch(
        epoch if training else 0
    )

    loss_sums = {
        "coordinate_loss": 0.0,
        "stroke_end_loss": 0.0,
        "sequence_end_loss": 0.0,
        "character_completion_loss": 0.0,
    }

    coordinate_count = 0
    termination_count = 0
    sample_count = 0
    batch_count = 0

    gradient_norm_sum = 0.0
    maximum_gradient_norm = 0.0
    clipped_steps = 0

    stroke_metrics = BinaryClassificationMetrics()
    sequence_metrics = BinaryClassificationMetrics()
    character_metrics = BinaryClassificationMetrics()

    synchronize_device(device)

    start_time = time.perf_counter()

    for aligned_batch in loader:
        aligned_batch = aligned_batch.to(device)

        batch = aligned_batch.handwriting

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            prediction = model(
                text_tokens=batch.text_tokens,
                decoder_inputs=batch.decoder_inputs,
                text_padding_mask=batch.text_padding_mask,
                trajectory_padding_mask=(
                    batch.trajectory_padding_mask
                ),
                character_positions=(
                    aligned_batch.character_positions
                ),
            )

            result = loss_function(
                prediction=prediction,
                trajectory_targets=batch.trajectory_targets,
                character_completion_targets=(
                    aligned_batch.character_completion_targets
                ),
                trajectory_padding_mask=(
                    batch.trajectory_padding_mask
                ),
            )

            if not torch.isfinite(result.total_loss):
                raise FloatingPointError(
                    f"Nonfinite loss during {mode}"
                )

            if training:
                result.total_loss.backward()

                gradient_norm = (
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=configuration[
                            "maximum_gradient_norm"
                        ],
                        error_if_nonfinite=True,
                    ).item()
                )

                optimizer.step()

                gradient_norm_sum += gradient_norm

                maximum_gradient_norm = max(
                    maximum_gradient_norm,
                    gradient_norm,
                )

                clipped_steps += int(
                    gradient_norm
                    > configuration["maximum_gradient_norm"]
                )

        trajectory_loss = result.trajectory_loss

        current_coordinate_count = int(
            trajectory_loss.coordinate_point_count.item()
        )

        current_termination_count = int(
            trajectory_loss.termination_point_count.item()
        )

        loss_sums["coordinate_loss"] += (
            trajectory_loss.coordinate_loss.item()
            * current_coordinate_count
        )

        loss_sums["stroke_end_loss"] += (
            trajectory_loss.stroke_end_loss.item()
            * current_termination_count
        )

        loss_sums["sequence_end_loss"] += (
            trajectory_loss.sequence_end_loss.item()
            * current_termination_count
        )

        loss_sums["character_completion_loss"] += (
            result.character_completion_loss.item()
            * current_termination_count
        )

        coordinate_count += current_coordinate_count
        termination_count += current_termination_count
        sample_count += batch.batch_size
        batch_count += 1

        # Classification metrics are collected on validation
        # data to avoid additional training synchronization.
        if not training:
            valid_mask = batch.valid_trajectory_mask

            stroke_metrics.update(
                probabilities=(
                    prediction.trajectory.stroke_end_probabilities
                ),
                targets=batch.trajectory_targets[:, :, 2],
                valid_mask=valid_mask,
            )

            sequence_metrics.update(
                probabilities=(
                    prediction.trajectory.sequence_end_probabilities
                ),
                targets=batch.trajectory_targets[:, :, 3],
                valid_mask=valid_mask,
            )

            character_metrics.update(
                probabilities=(
                    prediction.character_completion_probabilities
                ),
                targets=(
                    aligned_batch.character_completion_targets
                ),
                valid_mask=valid_mask,
            )

        if (
            batch_count
            % configuration["logging_interval"]
            == 0
        ):
            print(
                f"Epoch {epoch} | {mode} | "
                f"Batch {batch_count}/{len(loader)} | "
                f"Loss {result.total_loss.item():.4f}",
                flush=True,
            )

    synchronize_device(device)

    elapsed_seconds = time.perf_counter() - start_time

    losses = {
        name: value / (
            coordinate_count
            if name == "coordinate_loss"
            else termination_count
        )
        for name, value in loss_sums.items()
    }

    trajectory_configuration = (
        loss_function.trajectory_loss.configuration
    )

    total_loss = (
        trajectory_configuration.coordinate_loss_weight
        * losses["coordinate_loss"]
        + trajectory_configuration.stroke_end_loss_weight
        * losses["stroke_end_loss"]
        + trajectory_configuration.sequence_end_loss_weight
        * losses["sequence_end_loss"]
        + loss_function.character_configuration.loss_weight
        * losses["character_completion_loss"]
    )

    summary = {
        "mode": mode,
        "epoch": epoch,
        "sample_count": sample_count,
        "batch_count": batch_count,
        "coordinate_point_count": coordinate_count,
        "termination_point_count": termination_count,
        **losses,
        "total_loss": total_loss,
        "elapsed_seconds": elapsed_seconds,
        "samples_per_second": (
            sample_count / elapsed_seconds
        ),
    }

    if training:
        summary["gradient_metrics"] = {
            "mean_gradient_norm": (
                gradient_norm_sum / batch_count
            ),
            "maximum_gradient_norm": maximum_gradient_norm,
            "clipped_step_fraction": (
                clipped_steps / batch_count
            ),
        }
    else:
        summary["stroke_end_metrics"] = (
            stroke_metrics.summarize()
        )

        summary["sequence_end_metrics"] = (
            sequence_metrics.summarize()
        )

        summary["character_completion_metrics"] = (
            character_metrics.summarize()
        )

    assert sample_count == len(loader.dataset)
    assert batch_count == len(loader)

    return summary


def evaluate_generation(
    model: AlignmentGuidedHandwritingModel,
    tokenizer: CharacterTokenizer,
    normalization: NormalizationParameters,
    configuration: dict,
    epoch: int,
) -> dict:
    """Generate and render a fixed suite of evaluation prompts."""
    generator = AlignmentGuidedHandwritingGenerator(
        model=model,
        tokenizer=tokenizer,
    )

    generation_configuration = (
        AlignmentGenerationConfiguration(
            **configuration["generation_configuration"]
        )
    )

    destination = (
        Path(configuration["generation_directory"])
        / f"epoch_{epoch:02d}"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    prompts = configuration["evaluation_prompts"]

    figure, axes = plt.subplots(
        len(prompts),
        1,
        figsize=(12, 2.5 * len(prompts)),
        squeeze=False,
    )

    records = []

    for index, text in enumerate(prompts):
        result = generator.generate(
            text=text,
            configuration=generation_configuration,
        )

        handwriting = (
            reconstruct_generated_handwriting(
                result.generation,
                normalization,
            )
        )

        sample_directory = (
            destination / f"sample_{index + 1:02d}"
        )

        sample_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        png_path = (
            sample_directory / "handwriting.png"
        )

        png_path.write_bytes(
            render_png(handwriting)
        )

        (
            sample_directory / "handwriting.svg"
        ).write_text(
            render_svg(handwriting),
            encoding="utf-8",
        )

        positions = result.character_positions.tolist()

        durations = {
            str(position): positions.count(position)
            for position in sorted(set(positions))
        }

        record = {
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
            "character_durations": durations,
            "elapsed_seconds": (
                result.generation.elapsed_seconds
            ),
        }

        records.append(record)

        write_json(
            sample_directory / "summary.json",
            record,
        )

        axis = axes[index, 0]

        axis.imshow(mpimg.imread(png_path))

        axis.set_title(
            f"{text!r} | "
            f"Points: {record['number_of_points']} | "
            f"Characters: "
            f"{record['completed_characters']}/"
            f"{record['expected_characters']}",
            fontsize=11,
        )

        axis.axis("off")

        print(
            json.dumps(record, allow_nan=False),
            flush=True,
        )

    figure.tight_layout()

    figure.savefig(
        destination / "comparison.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)

    summary = {
        "epoch": epoch,
        "generation_configuration": asdict(
            generation_configuration
        ),
        "samples": records,
        "completed_sequences": sum(
            record["completed"] for record in records
        ),
        "sample_count": len(records),
    }

    write_json(
        destination / "summary.json",
        summary,
    )

    return summary


def main() -> None:
    """Train the model and evaluate free generation after every epoch."""
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of additional epochs to execute.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the latest alignment-guided checkpoint.",
    )

    arguments = parser.parse_args()

    configuration = load_json(CONFIGURATION_PATH)

    number_of_epochs = (
        arguments.epochs
        if arguments.epochs is not None
        else configuration["number_of_epochs"]
    )

    if number_of_epochs <= 0:
        raise ValueError(
            "Number of epochs must be positive"
        )

    device = torch.device(configuration["device"])

    torch.manual_seed(configuration["random_seed"])

    model_configuration_path = Path(
        configuration["model_configuration_path"]
    )

    loss_configuration_path = Path(
        configuration["loss_configuration_path"]
    )

    model_configuration = (
        HandwritingModelConfiguration(
            **load_json(model_configuration_path)
        )
    )

    loss_configuration = load_json(
        loss_configuration_path
    )

    tokenizer_configuration = load_json(
        Path("configs/tokenizer.json")
    )

    tokenizer = CharacterTokenizer(
        characters=tuple(
            tokenizer_configuration["characters"]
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

    loss_function = AlignmentGuidedLoss(
        trajectory_configuration=(
            TrajectoryLossConfiguration(
                **loss_configuration["trajectory"]
            )
        ),
        character_configuration=(
            CharacterCompletionLossConfiguration(
                **loss_configuration["character_completion"]
            )
        ),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=configuration["learning_rate"],
        weight_decay=configuration["weight_decay"],
    )

    loaders = {
        partition: create_alignment_data_loader(
            partition,
            batch_size=configuration["batch_size"],
            random_seed=configuration["random_seed"],
        )
        for partition in ("training", "validation")
    }

    checkpoint_directory = Path(
        configuration["checkpoint_directory"]
    )

    checkpoint_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    latest_checkpoint = (
        checkpoint_directory / "latest.pt"
    )

    best_checkpoint = (
        checkpoint_directory / "best.pt"
    )

    report_path = (
        Path(configuration["report_directory"])
        / "summary.json"
    )

    provenance_paths = [
        CONFIGURATION_PATH,
        model_configuration_path,
        loss_configuration_path,
        Path("configs/tokenizer.json"),
        Path("configs/normalization.json"),
        Path(
            "reports/alignment_data_preparation/summary.json"
        ),
        Path(
            "reports/training_data_preparation/summary.json"
        ),
    ]

    provenance = {
        str(path): calculate_file_fingerprint(path)
        for path in provenance_paths
    }

    history = []
    completed_epochs = 0
    best_validation_loss = float("inf")

    if arguments.resume:
        checkpoint = torch.load(
            latest_checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["provenance"] != provenance:
            raise ValueError(
                "Checkpoint provenance mismatch"
            )

        if checkpoint["training_device"] != str(device):
            raise ValueError(
                "Checkpoint device mismatch"
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        history = checkpoint["training_history"]

        completed_epochs = checkpoint["completed_epochs"]

        best_validation_loss = checkpoint[
            "best_validation_loss"
        ]

        restore_random_states(
            checkpoint["random_states"],
            device,
        )

    elif (
        latest_checkpoint.exists()
        or best_checkpoint.exists()
        or report_path.exists()
    ):
        raise FileExistsError(
            "Existing training artifacts found. "
            "Use --resume to continue training."
        )

    print("=== ALIGNMENT-GUIDED TRAINING ===")

    print("Device:", device)

    print(
        "Trainable parameters:",
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    )

    print("Completed epochs:", completed_epochs)
    print("Additional epochs:", number_of_epochs)

    for epoch in range(
        completed_epochs + 1,
        completed_epochs + number_of_epochs + 1,
    ):
        training = execute_epoch(
            model=model,
            loss_function=loss_function,
            loader=loaders["training"],
            device=device,
            epoch=epoch,
            configuration=configuration,
            optimizer=optimizer,
        )

        validation = execute_epoch(
            model=model,
            loss_function=loss_function,
            loader=loaders["validation"],
            device=device,
            epoch=epoch,
            configuration=configuration,
        )

        assert training["sample_count"] == 21060
        assert validation["sample_count"] == 2706

        assert (
            training["termination_point_count"]
            == 5816306
        )

        assert (
            validation["termination_point_count"]
            == 708887
        )

        print("\n=== EPOCH RESULTS ===")

        print(json.dumps({
            "training": training,
            "validation": validation,
        }, indent=2, allow_nan=False))

        print("\n=== GENERATION EVALUATION ===")

        generation = evaluate_generation(
            model=model,
            tokenizer=tokenizer,
            normalization=normalization,
            configuration=configuration,
            epoch=epoch,
        )

        is_best = (
            validation["total_loss"]
            < best_validation_loss
        )

        if is_best:
            best_validation_loss = (
                validation["total_loss"]
            )

        history.append({
            "epoch": epoch,
            "training": training,
            "validation": validation,
            "generation": generation,
            "is_best_model": is_best,
        })

        checkpoint = {
            "format_version": 1,
            "architecture": "alignment_guided_transformer",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "completed_epochs": epoch,
            "best_validation_loss": best_validation_loss,
            "training_history": history,
            "provenance": provenance,
            "training_device": str(device),
            "random_states": capture_random_states(
                device
            ),
        }

        if is_best:
            atomic_save(
                checkpoint,
                best_checkpoint,
            )

        atomic_save(
            checkpoint,
            latest_checkpoint,
        )

        write_json(
            report_path,
            {
                "experiment": "alignment_guided_training",
                "completed_epochs": epoch,
                "configuration": configuration,
                "model_configuration": asdict(
                    model_configuration
                ),
                "loss_configuration": loss_configuration,
                "best_validation_loss": best_validation_loss,
                "training_history": history,
                "provenance": provenance,
            },
        )

        print("\nCheckpoint:", latest_checkpoint)
        print("Report:", report_path)


if __name__ == "__main__":
    main()
