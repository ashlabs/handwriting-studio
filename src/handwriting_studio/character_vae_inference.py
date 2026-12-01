
"""Inference utilities for the trained character trajectory CVAE."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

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


@dataclass(frozen=True)
class CharacterGenerationConfiguration:
    """Configure reproducible character trajectory generation."""

    random_seed: int = 42
    variation_scale: float = 0.5
    stroke_end_threshold: float = 0.5
    sampling_method: str = "character_specific"

    def __post_init__(self) -> None:
        """Validate generation settings."""
        if not 0 <= self.random_seed < 2**63:
            raise ValueError("Invalid random seed")

        if not math.isfinite(self.variation_scale):
            raise ValueError("Variation scale must be finite")

        if not 0.0 <= self.variation_scale <= 2.0:
            raise ValueError(
                "Variation scale must be between 0 and 2"
            )

        if not 0.0 < self.stroke_end_threshold < 1.0:
            raise ValueError("Invalid stroke threshold")

        if self.sampling_method not in (
            "standard_normal",
            "character_specific",
        ):
            raise ValueError("Unsupported sampling method")


@dataclass(frozen=True)
class GeneratedCharacter:
    """Represent a newly generated local character trajectory."""

    character: str

    # Shape: (number_of_points, 2).
    coordinates: NDArray[np.float64]

    # Shape: (number_of_points,).
    stroke_endings: NDArray[np.bool_]


class CharacterVAEGenerator:
    """Generate local character trajectories using a trained CVAE."""

    def __init__(
        self,
        checkpoint_path: Path,
        statistics_path: Path,
        device: str = "mps",
    ) -> None:
        """Load and validate model and latent sampling artifacts."""
        self.device = torch.device(device)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        statistics = torch.load(
            statistics_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["architecture"] != (
            "character_trajectory_cvae"
        ):
            raise ValueError("Incompatible model architecture")

        if statistics["checkpoint_sha256"] != (
            calculate_file_fingerprint(checkpoint_path)
        ):
            raise ValueError("Checkpoint fingerprint mismatch")

        if (
            checkpoint["supported_characters"]
            != SUPPORTED_CHARACTERS
            or statistics["supported_characters"]
            != SUPPORTED_CHARACTERS
        ):
            raise ValueError("Character vocabulary mismatch")

        self.checkpoint_epoch = checkpoint["completed_epochs"]

        self.model = CharacterTrajectoryVAE(
            CharacterVAEConfiguration(
                **checkpoint["model_configuration"]
            )
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.model.eval()

        self.means = statistics["means"].float()
        self.cholesky_factors = (
            statistics["cholesky_factors"].float()
        )

        number_of_classes = len(SUPPORTED_CHARACTERS)

        latent_dimension = (
            self.model.configuration.latent_dimension
        )

        if self.means.shape != (
            number_of_classes,
            latent_dimension,
        ):
            raise ValueError("Invalid latent mean dimensions")

        if self.cholesky_factors.shape != (
            number_of_classes,
            latent_dimension,
            latent_dimension,
        ):
            raise ValueError("Invalid covariance dimensions")

        if not (
            torch.isfinite(self.means).all()
            and torch.isfinite(self.cholesky_factors).all()
        ):
            raise ValueError("Nonfinite latent statistics")

        if not all(
            torch.isfinite(parameter).all()
            for parameter in self.model.parameters()
        ):
            raise ValueError("Nonfinite model parameters")

    @staticmethod
    def validate_text(text: str) -> None:
        """Validate supported single-line text."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        if not text.strip():
            raise ValueError("Input text must not be empty")

        if len(text) > 120:
            raise ValueError(
                "Input text must not exceed 120 characters"
            )

        unsupported = sorted(
            set(text) - set(SUPPORTED_CHARACTERS + " ")
        )

        if unsupported:
            raise ValueError(
                f"Unsupported characters: {unsupported!r}"
            )

    @torch.no_grad()
    def generate(
        self,
        text: str,
        configuration: CharacterGenerationConfiguration = (
            CharacterGenerationConfiguration()
        ),
    ) -> list[GeneratedCharacter]:
        """Generate an independent trajectory for each nonspace character."""
        self.validate_text(text)

        characters = [
            character
            for character in text
            if character != " "
        ]

        labels = torch.tensor(
            [
                SUPPORTED_CHARACTERS.index(character)
                for character in characters
            ],
            dtype=torch.int64,
        )

        random_generator = (
            torch.Generator(device="cpu")
            .manual_seed(configuration.random_seed)
        )

        noise = torch.randn(
            len(characters),
            self.model.configuration.latent_dimension,
            generator=random_generator,
        )

        if configuration.sampling_method == "character_specific":
            transformed_noise = torch.bmm(
                self.cholesky_factors[labels],
                noise.unsqueeze(-1),
            ).squeeze(-1)

            latent_vectors = (
                self.means[labels]
                + configuration.variation_scale
                * transformed_noise
            )
        else:
            latent_vectors = (
                configuration.variation_scale * noise
            )

        prediction = self.model.decode(
            latent_vectors.to(self.device),
            labels.to(self.device),
        )

        if not (
            torch.isfinite(prediction.coordinates).all()
            and torch.isfinite(prediction.stroke_end_logits).all()
        ):
            raise FloatingPointError(
                "Nonfinite generated trajectory"
            )

        coordinates = (
            prediction.coordinates
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        stroke_endings = (
            prediction.stroke_end_logits.sigmoid()
            >= configuration.stroke_end_threshold
        ).cpu().numpy()

        # Terminate every character independently.
        stroke_endings[:, -1] = True

        return [
            GeneratedCharacter(
                character=character,
                coordinates=coordinates[index],
                stroke_endings=stroke_endings[index],
            )
            for index, character in enumerate(characters)
        ]
