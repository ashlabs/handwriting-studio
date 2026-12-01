
"""Evaluate latent sampling strategies for the trained character CVAE.

Character-specific latent statistics are estimated exclusively
from training trajectories. Generation uses newly sampled latent
vectors rather than retrieved character trajectories.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from handwriting_studio.character_trajectory_preprocessing import (
    SUPPORTED_CHARACTERS,
)
from handwriting_studio.character_trajectory_vae import (
    CharacterTrajectoryVAE,
    CharacterVAEConfiguration,
)
from handwriting_studio.handwriting_dataset import (
    calculate_file_fingerprint,
)


CHECKPOINT_PATH = Path(
    "checkpoints/character_vae/best.pt"
)

TRAINING_CACHE_PATH = Path(
    "data/processed/character_local/training.npz"
)

DATA_REPORT_PATH = Path(
    "reports/character_local_data/summary.json"
)

OUTPUT_DIRECTORY = Path(
    "outputs/character_vae_sampling"
)

EXPERIMENTS = {
    "A": ("standard_normal", 1.0),
    "B1": ("standard_normal", 0.75),
    "B2": ("standard_normal", 0.50),
    "B3": ("standard_normal", 0.25),
    "C1": ("character_specific", 1.0),
    "C2": ("character_specific", 0.50),
}

EVALUATION_SEEDS = (42, 123, 456, 789)

STROKE_END_THRESHOLD = 0.5

BATCH_SIZE = 1024

COVARIANCE_REGULARIZATION = 1e-5


@torch.no_grad()
def estimate_latent_statistics(
    model: CharacterTrajectoryVAE,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate class-conditional aggregate posterior statistics.

    Returns:
        Means: Tensor of shape (C, Z).
        Cholesky factors: Tensor of shape (C, Z, Z).
        Sample counts: Tensor of shape (C,).
    """
    data_report = json.loads(
        DATA_REPORT_PATH.read_text(encoding="utf-8")
    )

    expected_fingerprint = data_report[
        "partitions"
    ]["training"]["cache_sha256"]

    if calculate_file_fingerprint(
        TRAINING_CACHE_PATH
    ) != expected_fingerprint:
        raise ValueError("Training cache fingerprint mismatch")

    with np.load(
        TRAINING_CACHE_PATH,
        allow_pickle=False,
    ) as cache:
        trajectories = torch.from_numpy(
            cache["trajectories"]
        )

        labels = torch.from_numpy(
            cache["character_labels"]
        )

    loader = DataLoader(
        TensorDataset(trajectories, labels),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    number_of_classes = len(SUPPORTED_CHARACTERS)

    latent_dimension = (
        model.configuration.latent_dimension
    )

    counts = torch.zeros(
        number_of_classes,
        dtype=torch.int64,
    )

    mean_sums = torch.zeros(
        number_of_classes,
        latent_dimension,
        dtype=torch.float64,
    )

    second_moment_sums = torch.zeros(
        number_of_classes,
        latent_dimension,
        latent_dimension,
        dtype=torch.float64,
    )

    for batch_index, (features, labels) in enumerate(
        loader,
        start=1,
    ):
        means, log_variances = model.encode(
            features.to(device),
            labels.to(device),
        )

        means = means.cpu().to(torch.float64)

        variances = (
            log_variances.exp()
            .cpu()
            .to(torch.float64)
        )

        if not (
            torch.isfinite(means).all()
            and torch.isfinite(variances).all()
        ):
            raise FloatingPointError(
                "Nonfinite posterior statistics"
            )

        for class_index in labels.unique().tolist():
            selected = labels == class_index

            class_means = means[selected]

            class_variances = variances[selected]

            counts[class_index] += int(
                selected.sum()
            )

            mean_sums[class_index] += (
                class_means.sum(dim=0)
            )

            second_moment_sums[class_index] += (
                class_means.T @ class_means
                + torch.diag(
                    class_variances.sum(dim=0)
                )
            )

        if batch_index % 50 == 0:
            print(
                f"Encoded {int(counts.sum()):,} characters",
                flush=True,
            )

    if torch.any(counts == 0):
        raise ValueError(
            "Missing character class in training data"
        )

    means = mean_sums / counts[:, None]

    second_moments = (
        second_moment_sums
        / counts[:, None, None]
    )

    covariances = (
        second_moments
        - means[:, :, None] * means[:, None, :]
    )

    # Ensure numerical symmetry before decomposition.
    covariances = (
        covariances
        + covariances.transpose(-1, -2)
    ) / 2

    identity = torch.eye(
        latent_dimension,
        dtype=torch.float64,
    )

    covariances += (
        COVARIANCE_REGULARIZATION * identity
    )

    factors = torch.linalg.cholesky(covariances)

    return (
        means.to(torch.float32),
        factors.to(torch.float32),
        counts,
    )


def plot_character(
    axis: plt.Axes,
    coordinates: np.ndarray,
    stroke_endings: np.ndarray,
) -> None:
    """Render character geometry without connecting separate strokes."""
    start = 0

    for end in np.flatnonzero(stroke_endings):
        stroke = coordinates[start:end + 1]

        if len(stroke):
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
def main() -> None:
    """Compare six sampling strategies using the frozen model."""
    device = torch.device("mps")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["architecture"] != (
        "character_trajectory_cvae"
    ):
        raise ValueError("Incompatible checkpoint")

    if checkpoint["completed_epochs"] != 95:
        raise ValueError(
            "Expected the epoch 95 checkpoint"
        )

    if checkpoint["supported_characters"] != (
        SUPPORTED_CHARACTERS
    ):
        raise ValueError("Character vocabulary mismatch")

    for path, fingerprint in (
        checkpoint["provenance"].items()
    ):
        if calculate_file_fingerprint(
            Path(path)
        ) != fingerprint:
            raise ValueError(
                f"Provenance mismatch: {path}"
            )

    model = CharacterTrajectoryVAE(
        CharacterVAEConfiguration(
            **checkpoint["model_configuration"]
        )
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== LATENT SAMPLING EVALUATION ===")

    print("Checkpoint epoch:", checkpoint["completed_epochs"])

    print("\nEstimating character-specific latent statistics")

    means, factors, counts = (
        estimate_latent_statistics(
            model,
            device,
        )
    )

    assert torch.isfinite(means).all()
    assert torch.isfinite(factors).all()

    print("Encoded training samples:", int(counts.sum()))

    torch.save(
        {
            "supported_characters": SUPPORTED_CHARACTERS,
            "means": means,
            "cholesky_factors": factors,
            "sample_counts": counts,
            "checkpoint_sha256": calculate_file_fingerprint(
                CHECKPOINT_PATH
            ),
            "training_cache_sha256": calculate_file_fingerprint(
                TRAINING_CACHE_PATH
            ),
        },
        OUTPUT_DIRECTORY / "latent_statistics.pt",
    )

    character_groups = {
        "uppercase": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "lowercase": "abcdefghijklmnopqrstuvwxyz",
        "digits": "0123456789",
    }

    experiment_summaries = []

    for experiment, (distribution, scale) in (
        EXPERIMENTS.items()
    ):
        print(
            f"\nExperiment {experiment}: "
            f"{distribution}, scale={scale}",
            flush=True,
        )

        destination = OUTPUT_DIRECTORY / experiment

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        generated_count = 0

        stroke_counts = []

        diversity_scores = []

        for group_name, characters in (
            character_groups.items()
        ):
            class_indices = torch.tensor(
                [
                    SUPPORTED_CHARACTERS.index(character)
                    for character in characters
                ],
                dtype=torch.int64,
            )

            figure, axes = plt.subplots(
                len(characters),
                len(EVALUATION_SEEDS),
                figsize=(
                    2.4 * len(EVALUATION_SEEDS),
                    1.25 * len(characters),
                ),
                squeeze=False,
            )

            generated_coordinates = []

            for column, seed in enumerate(
                EVALUATION_SEEDS
            ):
                random_generator = (
                    torch.Generator(device="cpu")
                    .manual_seed(seed)
                )

                noise = torch.randn(
                    len(characters),
                    model.configuration.latent_dimension,
                    generator=random_generator,
                )

                if distribution == "standard_normal":
                    latent_vectors = scale * noise

                else:
                    transformed_noise = torch.bmm(
                        factors[class_indices],
                        noise.unsqueeze(-1),
                    ).squeeze(-1)

                    latent_vectors = (
                        means[class_indices]
                        + scale * transformed_noise
                    )

                prediction = model.decode(
                    latent_vectors.to(device),
                    class_indices.to(device),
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
                        "Nonfinite generated trajectory"
                    )

                coordinates = (
                    prediction.coordinates
                    .cpu()
                    .numpy()
                )

                stroke_endings = (
                    prediction.stroke_end_logits
                    .sigmoid()
                    >= STROKE_END_THRESHOLD
                ).cpu().numpy()

                stroke_endings[:, -1] = True

                generated_coordinates.append(
                    coordinates
                )

                for row, character in enumerate(
                    characters
                ):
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

                    stroke_counts.append(
                        int(stroke_endings[row].sum())
                    )

                    generated_count += 1

            coordinate_stack = np.stack(
                generated_coordinates,
                axis=0,
            )

            # Measure coordinate variation across seeds.
            character_variation = (
                coordinate_stack.std(axis=0)
                .mean(axis=(1, 2))
            )

            diversity_scores.extend(
                character_variation.tolist()
            )

            figure.tight_layout()

            figure.savefig(
                destination / f"{group_name}.png",
                dpi=130,
                bbox_inches="tight",
            )

            plt.close(figure)

        summary = {
            "experiment": experiment,
            "distribution": distribution,
            "variation_scale": scale,
            "generated_characters": generated_count,
            "mean_stroke_count": float(
                np.mean(stroke_counts)
            ),
            "minimum_stroke_count": min(stroke_counts),
            "maximum_stroke_count": max(stroke_counts),
            "mean_coordinate_variation": float(
                np.mean(diversity_scores)
            ),
        }

        experiment_summaries.append(summary)

        print(json.dumps(summary, indent=2))

    report = {
        "experiment": "character_vae_latent_sampling",
        "checkpoint_epoch": checkpoint["completed_epochs"],
        "checkpoint_sha256": calculate_file_fingerprint(
            CHECKPOINT_PATH
        ),
        "training_samples_encoded": int(counts.sum()),
        "latent_statistics_source": "training_only",
        "covariance_regularization": (
            COVARIANCE_REGULARIZATION
        ),
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "stroke_end_threshold": STROKE_END_THRESHOLD,
        "experiment_summaries": experiment_summaries,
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

    print("\n=== SAMPLING EVALUATION COMPLETE ===")

    print("Report:", report_path)


if __name__ == "__main__":
    main()
