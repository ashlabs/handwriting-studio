
"""Train and evaluate the character-conditioned trajectory VAE."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import (
    DataLoader,
    TensorDataset,
    WeightedRandomSampler,
)

from handwriting_studio.character_trajectory_preprocessing import (
    CHARACTER_POINT_COUNT,
    SUPPORTED_CHARACTERS,
)
from handwriting_studio.character_trajectory_vae import (
    CharacterTrajectoryVAE,
    CharacterVAEConfiguration,
    CharacterVAEOutput,
)
from handwriting_studio.character_vae_loss import (
    calculate_character_vae_loss,
)
from handwriting_studio.handwriting_dataset import (
    calculate_file_fingerprint,
)
from handwriting_studio.checkpoint_management import (
    atomic_save,
    capture_random_states,
    restore_random_states,
)


CONFIGURATION_PATH = Path(
    "configs/training_character_vae.json"
)

DATA_DIRECTORY = Path(
    "data/processed/character_local"
)

DATA_REPORT_PATH = Path(
    "reports/character_local_data/summary.json"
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
    """Write a structured report atomically."""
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
    """Synchronize accelerator operations."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def load_character_dataset(
    partition: str,
    metadata: dict,
) -> TensorDataset:
    """Load a verified character trajectory dataset."""
    cache_path = DATA_DIRECTORY / f"{partition}.npz"

    if calculate_file_fingerprint(cache_path) != (
        metadata["cache_sha256"]
    ):
        raise ValueError(
            f"Cache fingerprint mismatch: {partition}"
        )

    with np.load(
        cache_path,
        allow_pickle=False,
    ) as cache:
        trajectories = cache["trajectories"]
        labels = cache["character_labels"]

    expected_shape = (
        metadata["character_samples"],
        CHARACTER_POINT_COUNT,
        3,
    )

    if trajectories.shape != expected_shape:
        raise ValueError(
            "Unexpected trajectory shape"
        )

    if trajectories.dtype != np.float32:
        raise ValueError(
            "Unexpected trajectory data type"
        )

    if labels.dtype != np.int64:
        raise ValueError(
            "Unexpected label data type"
        )

    if labels.shape != (len(trajectories),):
        raise ValueError(
            "Unexpected label shape"
        )

    if not np.isfinite(trajectories).all():
        raise ValueError(
            "Nonfinite trajectory features"
        )

    if (
        labels.min() < 0
        or labels.max() >= len(SUPPORTED_CHARACTERS)
    ):
        raise ValueError(
            "Invalid character labels"
        )

    return TensorDataset(
        torch.from_numpy(trajectories),
        torch.from_numpy(labels),
    )


def create_training_loader(
    dataset: TensorDataset,
    batch_size: int,
    random_seed: int,
    epoch: int,
) -> DataLoader:
    """Sample character classes with equal expected probability."""
    labels = dataset.tensors[1]

    class_counts = torch.bincount(
        labels,
        minlength=len(SUPPORTED_CHARACTERS),
    )

    if torch.any(class_counts == 0):
        raise ValueError(
            "Training dataset has missing classes"
        )

    class_weights = (
        1.0 / class_counts.to(torch.float64)
    )

    sample_weights = class_weights[labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(
            random_seed + epoch
        ),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        generator=torch.Generator().manual_seed(
            random_seed + epoch
        ),
    )


def calculate_kl_weight(
    epoch: int,
    configuration: dict,
) -> float:
    """Increase KL regularization during initial training."""
    warmup_epochs = configuration["kl_warmup_epochs"]

    if warmup_epochs <= 0:
        return configuration["kl_weight"]

    return configuration["kl_weight"] * min(
        epoch / warmup_epochs,
        1.0,
    )


def execute_epoch(
    model: CharacterTrajectoryVAE,
    loader: DataLoader,
    device: torch.device,
    configuration: dict,
    epoch: int,
    kl_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """Execute a complete training or validation epoch."""
    training = optimizer is not None

    model.train(training)

    loss_sums = {
        "total_loss": 0.0,
        "coordinate_loss": 0.0,
        "stroke_end_loss": 0.0,
        "kl_divergence": 0.0,
    }

    sample_count = 0
    batch_count = 0

    class_count = torch.zeros(
        len(SUPPORTED_CHARACTERS),
        dtype=torch.float64,
    )

    class_coordinate_error = torch.zeros_like(
        class_count
    )

    class_stroke_error = torch.zeros_like(
        class_count
    )

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    # Use the same validation noise at each epoch.
    validation_generator = (
        torch.Generator(device="cpu")
        .manual_seed(configuration["random_seed"] + 10000)
    )

    synchronize_device(device)

    start_time = time.perf_counter()

    for trajectories, labels in loader:
        trajectories = trajectories.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            if training:
                output = model(
                    trajectories,
                    labels,
                )
            else:
                latent_mean, latent_log_variance = (
                    model.encode(
                        trajectories,
                        labels,
                    )
                )

                noise = torch.randn(
                    latent_mean.shape,
                    generator=validation_generator,
                ).to(device)

                latent_vectors = (
                    latent_mean
                    + torch.exp(
                        0.5 * latent_log_variance
                    ) * noise
                )

                output = CharacterVAEOutput(
                    prediction=model.decode(
                        latent_vectors,
                        labels,
                    ),
                    latent_mean=latent_mean,
                    latent_log_variance=(
                        latent_log_variance
                    ),
                )

            result = calculate_character_vae_loss(
                output=output,
                targets=trajectories,
                kl_weight=kl_weight,
                stroke_loss_weight=configuration[
                    "stroke_loss_weight"
                ],
                stroke_positive_weight=configuration[
                    "stroke_positive_weight"
                ],
            )

            if not torch.isfinite(result.total_loss):
                raise FloatingPointError(
                    "Nonfinite character VAE loss"
                )

            if training:
                result.total_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=configuration[
                        "maximum_gradient_norm"
                    ],
                    error_if_nonfinite=True,
                )

                optimizer.step()

        batch_size = len(labels)

        for name in loss_sums:
            loss_sums[name] += (
                getattr(result, name).item()
                * batch_size
            )

        sample_count += batch_size
        batch_count += 1

        if not training:
            with torch.no_grad():
                coordinate_errors = (
                    output.prediction.coordinates
                    - trajectories[:, :, :2]
                ).square().mean(dim=(1, 2))

                stroke_predictions = (
                    output.prediction.stroke_end_logits
                    .sigmoid()
                    >= configuration[
                        "stroke_end_threshold"
                    ]
                )

                stroke_targets = (
                    trajectories[:, :, 2] == 1
                )

                # Exclude the mandatory final stroke
                # ending from classification metrics.
                predicted_internal = (
                    stroke_predictions[:, :-1]
                )

                target_internal = (
                    stroke_targets[:, :-1]
                )

                true_positives += int(
                    (
                        predicted_internal
                        & target_internal
                    ).sum().item()
                )

                false_positives += int(
                    (
                        predicted_internal
                        & ~target_internal
                    ).sum().item()
                )

                false_negatives += int(
                    (
                        ~predicted_internal
                        & target_internal
                    ).sum().item()
                )

                stroke_errors = (
                    predicted_internal
                    != target_internal
                ).float().mean(dim=1)

                labels_cpu = labels.cpu()

                class_count += torch.bincount(
                    labels_cpu,
                    minlength=len(SUPPORTED_CHARACTERS),
                )

                class_coordinate_error += torch.bincount(
                    labels_cpu,
                    weights=(
                        coordinate_errors.cpu()
                        .to(torch.float64)
                    ),
                    minlength=len(SUPPORTED_CHARACTERS),
                )

                class_stroke_error += torch.bincount(
                    labels_cpu,
                    weights=(
                        stroke_errors.cpu()
                        .to(torch.float64)
                    ),
                    minlength=len(SUPPORTED_CHARACTERS),
                )

    synchronize_device(device)

    elapsed_seconds = time.perf_counter() - start_time

    summary = {
        "epoch": epoch,
        "mode": (
            "training" if training else "validation"
        ),
        "sample_count": sample_count,
        "batch_count": batch_count,
        "kl_weight": kl_weight,
        **{
            name: value / sample_count
            for name, value in loss_sums.items()
        },
        "elapsed_seconds": elapsed_seconds,
    }

    # Use the final KL weight for checkpoint comparison,
    # including epochs during the KL warmup period.
    summary["fixed_weight_loss"] = (
        summary["coordinate_loss"]
        + configuration["stroke_loss_weight"]
        * summary["stroke_end_loss"]
        + configuration["kl_weight"]
        * summary["kl_divergence"]
    )

    if not training:
        precision = (
            true_positives
            / max(true_positives + false_positives, 1)
        )

        recall = (
            true_positives
            / max(true_positives + false_negatives, 1)
        )

        f1_score = (
            2 * precision * recall
            / max(precision + recall, 1e-12)
        )

        summary["stroke_end_metrics"] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }

        per_class = {}

        for index, character in enumerate(
            SUPPORTED_CHARACTERS
        ):
            count = int(class_count[index].item())

            if count == 0:
                continue

            per_class[character] = {
                "sample_count": count,
                "coordinate_mse": (
                    class_coordinate_error[index].item()
                    / count
                ),
                "internal_stroke_error_rate": (
                    class_stroke_error[index].item()
                    / count
                ),
            }

        summary["per_class_metrics"] = per_class

        summary["macro_coordinate_mse"] = (
            sum(
                record["coordinate_mse"]
                for record in per_class.values()
            )
            / len(per_class)
        )

    assert sample_count == len(loader.dataset)

    return summary


def plot_character(
    axis,
    coordinates: np.ndarray,
    stroke_endings: np.ndarray,
) -> None:
    """Draw a local character while respecting pen lifts."""
    start = 0

    for end in np.flatnonzero(stroke_endings):
        stroke = coordinates[start:end + 1]

        if len(stroke) > 0:
            axis.plot(
                stroke[:, 0],
                stroke[:, 1],
                color="navy",
                linewidth=1.4,
                marker="." if len(stroke) == 1 else None,
            )

        start = end + 1

    axis.set_xlim(-1.15, 1.15)
    axis.set_ylim(1.15, -1.15)
    axis.set_aspect("equal")
    axis.axis("off")


@torch.no_grad()
def evaluate_generation(
    model: CharacterTrajectoryVAE,
    device: torch.device,
    configuration: dict,
    epoch: int,
) -> dict:
    """Generate every supported character from prior latent samples."""
    model.eval()

    destination = (
        Path(configuration["generation_directory"])
        / f"epoch_{epoch:03d}"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    character_groups = {
        "uppercase": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "lowercase": "abcdefghijklmnopqrstuvwxyz",
        "digits": "0123456789",
    }

    seeds = configuration["evaluation_seeds"]

    generated_count = 0

    generated_stroke_counts = []

    for group_name, characters in (
        character_groups.items()
    ):
        labels = torch.tensor(
            [
                SUPPORTED_CHARACTERS.index(character)
                for character in characters
            ],
            dtype=torch.int64,
            device=device,
        )

        figure, axes = plt.subplots(
            len(characters),
            len(seeds),
            figsize=(
                2.4 * len(seeds),
                1.25 * len(characters),
            ),
            squeeze=False,
        )

        for column, seed in enumerate(seeds):
            random_generator = (
                torch.Generator(device="cpu")
                .manual_seed(seed)
            )

            latent_vectors = torch.randn(
                len(characters),
                model.configuration.latent_dimension,
                generator=random_generator,
            ).to(device)

            prediction = model.decode(
                latent_vectors,
                labels,
            )

            if not (
                torch.isfinite(
                    prediction.coordinates
                ).all()
                and torch.isfinite(
                    prediction.stroke_end_logits
                ).all()
            ):
                raise FloatingPointError(
                    "Nonfinite generated character"
                )

            coordinates = (
                prediction.coordinates.cpu().numpy()
            )

            stroke_endings = (
                prediction.stroke_end_logits.sigmoid()
                >= configuration["stroke_end_threshold"]
            ).cpu().numpy()

            # Every generated character has a fixed
            # length and must end with a pen lift.
            stroke_endings[:, -1] = True

            for row, character in enumerate(characters):
                axis = axes[row, column]

                plot_character(
                    axis,
                    coordinates[row],
                    stroke_endings[row],
                )

                axis.set_title(
                    f"{character} | Seed {seed}",
                    fontsize=8,
                )

                generated_count += 1

                generated_stroke_counts.append(
                    int(stroke_endings[row].sum())
                )

        figure.tight_layout()

        figure.savefig(
            destination / f"{group_name}.png",
            dpi=130,
            bbox_inches="tight",
        )

        plt.close(figure)

    summary = {
        "epoch": epoch,
        "sampling_method": "standard_normal_prior",
        "evaluation_seeds": seeds,
        "generated_characters": generated_count,
        "expected_characters": (
            len(SUPPORTED_CHARACTERS) * len(seeds)
        ),
        "points_per_character": (
            model.configuration.number_of_points
        ),
        "mean_generated_stroke_count": float(
            np.mean(generated_stroke_counts)
        ),
        "minimum_generated_stroke_count": min(
            generated_stroke_counts
        ),
        "maximum_generated_stroke_count": max(
            generated_stroke_counts
        ),
    }

    write_json(
        destination / "summary.json",
        summary,
    )

    print(
        f"Generated character evaluation: "
        f"{generated_count} characters | {destination}",
        flush=True,
    )

    return summary


def main() -> None:
    """Train the character VAE and save periodic evaluations."""
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    arguments = parser.parse_args()

    configuration = load_json(
        CONFIGURATION_PATH
    )

    number_of_epochs = (
        arguments.epochs
        if arguments.epochs is not None
        else configuration["number_of_epochs"]
    )

    if number_of_epochs <= 0:
        raise ValueError(
            "Epoch count must be positive"
        )

    device = torch.device(
        configuration["device"]
    )

    torch.manual_seed(
        configuration["random_seed"]
    )

    data_report = load_json(
        DATA_REPORT_PATH
    )

    training_dataset = load_character_dataset(
        "training",
        data_report["partitions"]["training"],
    )

    validation_dataset = load_character_dataset(
        "validation",
        data_report["partitions"]["validation"],
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=configuration["batch_size"],
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(
            configuration["random_seed"]
        ),
    )

    model = CharacterTrajectoryVAE(
        CharacterVAEConfiguration()
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=configuration["learning_rate"],
        weight_decay=configuration["weight_decay"],
    )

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

    provenance = {
        str(path): calculate_file_fingerprint(path)
        for path in (
            CONFIGURATION_PATH,
            DATA_REPORT_PATH,
        )
    }

    completed_epochs = 0
    best_validation_loss = float("inf")
    best_epoch = None

    history = []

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

        if checkpoint["architecture"] != (
            "character_trajectory_cvae"
        ):
            raise ValueError(
                "Checkpoint architecture mismatch"
            )

        if checkpoint["training_device"] != str(device):
            raise ValueError(
                "Checkpoint device mismatch"
            )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        completed_epochs = checkpoint[
            "completed_epochs"
        ]

        best_validation_loss = checkpoint[
            "best_validation_loss"
        ]

        best_epoch = checkpoint["best_epoch"]

        history = checkpoint["training_history"]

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

    print("=== CHARACTER VAE TRAINING ===")

    print("Device:", device)

    print(
        "Trainable parameters:",
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    )

    print(
        "Training samples:",
        len(training_dataset),
    )

    print(
        "Validation samples:",
        len(validation_dataset),
    )

    print("Completed epochs:", completed_epochs)
    print("Additional epochs:", number_of_epochs)

    final_epoch = (
        completed_epochs + number_of_epochs
    )

    for epoch in range(
        completed_epochs + 1,
        final_epoch + 1,
    ):
        kl_weight = calculate_kl_weight(
            epoch,
            configuration,
        )

        training_loader = create_training_loader(
            dataset=training_dataset,
            batch_size=configuration["batch_size"],
            random_seed=configuration["random_seed"],
            epoch=epoch,
        )

        training = execute_epoch(
            model=model,
            loader=training_loader,
            device=device,
            configuration=configuration,
            epoch=epoch,
            kl_weight=kl_weight,
            optimizer=optimizer,
        )

        validation = execute_epoch(
            model=model,
            loader=validation_loader,
            device=device,
            configuration=configuration,
            epoch=epoch,
            kl_weight=kl_weight,
        )

        validation_selection_loss = (
            validation["fixed_weight_loss"]
        )

        is_best = (
            validation_selection_loss
            < best_validation_loss
        )

        if is_best:
            best_validation_loss = (
                validation_selection_loss
            )

            best_epoch = epoch

        epoch_record = {
            "epoch": epoch,
            "training": training,
            "validation": validation,
            "is_best_model": is_best,
        }

        history.append(epoch_record)

        checkpoint = {
            "format_version": 1,
            "architecture": (
                "character_trajectory_cvae"
            ),
            "model_configuration": asdict(
                model.configuration
            ),
            "supported_characters": (
                SUPPORTED_CHARACTERS
            ),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict()
            ),
            "completed_epochs": epoch,
            "best_epoch": best_epoch,
            "best_validation_loss": (
                best_validation_loss
            ),
            "training_history": history,
            "training_device": str(device),
            "provenance": provenance,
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

        evaluate_now = (
            epoch == 1
            or epoch % configuration[
                "evaluation_interval"
            ] == 0
            or epoch == final_epoch
        )

        if evaluate_now:
            atomic_save(
                checkpoint,
                checkpoint_directory
                / f"epoch_{epoch:03d}.pt",
            )

        report = {
            "experiment": "character_trajectory_cvae",
            "completed_epochs": epoch,
            "best_epoch": best_epoch,
            "best_validation_loss": (
                best_validation_loss
            ),
            "configuration": configuration,
            "model_configuration": asdict(
                model.configuration
            ),
            "provenance": provenance,
            "training_history": history,
        }

        write_json(
            report_path,
            report,
        )

        print(
            f"Epoch {epoch:03d}/{final_epoch:03d} | "
            f"Train {training['total_loss']:.6f} | "
            f"Val {validation['total_loss']:.6f} | "
            f"Coord {validation['coordinate_loss']:.6f} | "
            f"Macro MSE "
            f"{validation['macro_coordinate_mse']:.6f} | "
            f"KL {validation['kl_divergence']:.4f} | "
            f"Stroke F1 "
            f"{validation['stroke_end_metrics']['f1_score']:.4f} | "
            f"Time {training['elapsed_seconds']:.2f}s"
            + (" | Best" if is_best else ""),
            flush=True,
        )

        if evaluate_now:
            generation = evaluate_generation(
                model=model,
                device=device,
                configuration=configuration,
                epoch=epoch,
            )

            epoch_record["generation"] = generation

            # Update checkpoint and report with the
            # completed generation evaluation.
            checkpoint["training_history"] = history

            atomic_save(
                checkpoint,
                latest_checkpoint,
            )

            atomic_save(
                checkpoint,
                checkpoint_directory
                / f"epoch_{epoch:03d}.pt",
            )

            if is_best:
                atomic_save(
                    checkpoint,
                    best_checkpoint,
                )

            write_json(
                report_path,
                report,
            )

    print("\n=== TRAINING COMPLETE ===")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_validation_loss)
    print("Latest checkpoint:", latest_checkpoint)
    print("Best checkpoint:", best_checkpoint)
    print("Training report:", report_path)


if __name__ == "__main__":
    main()
