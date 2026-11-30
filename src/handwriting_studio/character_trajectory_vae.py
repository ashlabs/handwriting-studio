
"""Character-conditioned variational autoencoder for pen trajectories."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CharacterVAEConfiguration:
    """Configure the character trajectory generative model."""

    number_of_classes: int = 62
    number_of_points: int = 48
    embedding_dimension: int = 32
    latent_dimension: int = 32
    hidden_dimension: int = 512
    bottleneck_dimension: int = 256


@dataclass(frozen=True)
class CharacterVAEPrediction:
    """Decoded character coordinates and stroke-ending logits."""

    coordinates: torch.Tensor
    stroke_end_logits: torch.Tensor


@dataclass(frozen=True)
class CharacterVAEOutput:
    """Reconstructed trajectory and posterior distribution parameters."""

    prediction: CharacterVAEPrediction
    latent_mean: torch.Tensor
    latent_log_variance: torch.Tensor


class CharacterTrajectoryVAE(nn.Module):
    """Generate fixed-length trajectories conditioned on character labels."""

    def __init__(
        self,
        configuration: CharacterVAEConfiguration = (
            CharacterVAEConfiguration()
        ),
    ) -> None:
        """Initialize the conditional encoder and decoder."""
        super().__init__()

        self.configuration = configuration

        self.character_embedding = nn.Embedding(
            configuration.number_of_classes,
            configuration.embedding_dimension,
        )

        encoder_input_dimension = (
            configuration.number_of_points * 3
            + configuration.embedding_dimension
        )

        self.encoder = nn.Sequential(
            nn.Linear(
                encoder_input_dimension,
                configuration.hidden_dimension,
            ),
            nn.LayerNorm(configuration.hidden_dimension),
            nn.GELU(),
            nn.Linear(
                configuration.hidden_dimension,
                configuration.bottleneck_dimension,
            ),
            nn.LayerNorm(configuration.bottleneck_dimension),
            nn.GELU(),
        )

        self.latent_mean_head = nn.Linear(
            configuration.bottleneck_dimension,
            configuration.latent_dimension,
        )

        self.latent_log_variance_head = nn.Linear(
            configuration.bottleneck_dimension,
            configuration.latent_dimension,
        )

        decoder_input_dimension = (
            configuration.latent_dimension
            + configuration.embedding_dimension
        )

        self.decoder = nn.Sequential(
            nn.Linear(
                decoder_input_dimension,
                configuration.bottleneck_dimension,
            ),
            nn.LayerNorm(configuration.bottleneck_dimension),
            nn.GELU(),
            nn.Linear(
                configuration.bottleneck_dimension,
                configuration.hidden_dimension,
            ),
            nn.LayerNorm(configuration.hidden_dimension),
            nn.GELU(),
        )

        self.coordinate_head = nn.Linear(
            configuration.hidden_dimension,
            configuration.number_of_points * 2,
        )

        self.stroke_end_head = nn.Linear(
            configuration.hidden_dimension,
            configuration.number_of_points,
        )

    def encode(
        self,
        trajectories: torch.Tensor,
        character_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode trajectories into conditional latent distributions.

        Args:
            trajectories: Character trajectories of shape (B, T, 3).
            character_labels: Character class indices of shape (B,).

        Returns:
            Latent mean and log variance, each of shape (B, Z).
        """
        character_embeddings = self.character_embedding(
            character_labels
        )

        encoder_inputs = torch.cat(
            (
                trajectories.flatten(start_dim=1),
                character_embeddings,
            ),
            dim=1,
        )

        encoded = self.encoder(encoder_inputs)

        latent_mean = self.latent_mean_head(encoded)

        latent_log_variance = (
            self.latent_log_variance_head(encoded)
            .clamp(min=-10.0, max=10.0)
        )

        return latent_mean, latent_log_variance

    @staticmethod
    def reparameterize(
        latent_mean: torch.Tensor,
        latent_log_variance: torch.Tensor,
    ) -> torch.Tensor:
        """Sample latent vectors using differentiable reparameterization."""
        standard_deviation = torch.exp(
            0.5 * latent_log_variance
        )

        noise = torch.randn_like(
            standard_deviation
        )

        return (
            latent_mean
            + standard_deviation * noise
        )

    def decode(
        self,
        latent_vectors: torch.Tensor,
        character_labels: torch.Tensor,
    ) -> CharacterVAEPrediction:
        """Generate complete character trajectories from latent vectors.

        Args:
            latent_vectors: Latent samples of shape (B, Z).
            character_labels: Character class indices of shape (B,).

        Returns:
            Coordinates of shape (B, T, 2) and stroke logits
            of shape (B, T).
        """
        character_embeddings = self.character_embedding(
            character_labels
        )

        decoder_inputs = torch.cat(
            (
                latent_vectors,
                character_embeddings,
            ),
            dim=1,
        )

        decoded = self.decoder(decoder_inputs)

        coordinates = torch.tanh(
            self.coordinate_head(decoded)
        ).reshape(
            -1,
            self.configuration.number_of_points,
            2,
        )

        stroke_end_logits = self.stroke_end_head(
            decoded
        )

        return CharacterVAEPrediction(
            coordinates=coordinates,
            stroke_end_logits=stroke_end_logits,
        )

    def forward(
        self,
        trajectories: torch.Tensor,
        character_labels: torch.Tensor,
    ) -> CharacterVAEOutput:
        """Reconstruct trajectories through the variational latent space."""
        latent_mean, latent_log_variance = self.encode(
            trajectories,
            character_labels,
        )

        latent_vectors = self.reparameterize(
            latent_mean,
            latent_log_variance,
        )

        prediction = self.decode(
            latent_vectors,
            character_labels,
        )

        return CharacterVAEOutput(
            prediction=prediction,
            latent_mean=latent_mean,
            latent_log_variance=latent_log_variance,
        )
