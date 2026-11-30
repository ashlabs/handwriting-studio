
"""Alignment-guided probabilistic handwriting generation model.

Explicit character conditioning guides trajectory prediction.
A separate prediction head estimates character completion events.
"""

from dataclasses import dataclass

import torch
from torch import nn

from handwriting_studio.handwriting_model import (
    HandwritingModel,
)
from handwriting_studio.mixture_density_head import (
    TrajectoryDistribution,
)
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)


@dataclass(frozen=True)
class AlignmentGuidedPrediction:
    """Probabilistic trajectory and character completion predictions.

    Attributes:
        trajectory: Gaussian mixture and termination predictions.
        character_completion_logits: Unnormalized character
            completion predictions with shape (B, T).
    """

    trajectory: TrajectoryDistribution
    character_completion_logits: torch.Tensor

    @property
    def character_completion_probabilities(
        self,
    ) -> torch.Tensor:
        """Return character completion probabilities."""
        return torch.sigmoid(
            self.character_completion_logits
        )


class AlignmentGuidedHandwritingModel(HandwritingModel):
    """Conditional Transformer with explicit character progression."""

    def __init__(
        self,
        configuration: HandwritingModelConfiguration,
    ) -> None:
        """Initialize trajectory and character prediction modules."""
        super().__init__(configuration)

        self.character_completion_head = nn.Linear(
            configuration.model_dimension,
            1,
        )

        nn.init.xavier_uniform_(
            self.character_completion_head.weight
        )

        nn.init.zeros_(
            self.character_completion_head.bias
        )

    def predict_aligned_trajectory(
        self,
        decoder_inputs: torch.Tensor,
        encoder_memory: torch.Tensor,
        text_padding_mask: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
        character_positions: torch.Tensor,
    ) -> AlignmentGuidedPrediction:
        """Predict trajectory and character completion distributions.

        Character positions identify the current drawable
        character for each trajectory prediction.

        During training, positions are supplied by dataset
        alignment annotations. During generation, positions
        are maintained using predicted character completions.
        """
        decoder_representations = (
            self.transformer.decode_trajectory(
                decoder_inputs=decoder_inputs,
                encoder_memory=encoder_memory,
                text_padding_mask=text_padding_mask,
                trajectory_padding_mask=(
                    trajectory_padding_mask
                ),
                character_positions=character_positions,
            )
        )

        trajectory = self.mixture_density_head(
            decoder_representations
        )

        character_completion_logits = (
            self.character_completion_head(
                decoder_representations
            ).squeeze(-1)
        )

        return AlignmentGuidedPrediction(
            trajectory=trajectory,
            character_completion_logits=(
                character_completion_logits
            ),
        )

    def forward(
        self,
        text_tokens: torch.Tensor,
        decoder_inputs: torch.Tensor,
        text_padding_mask: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
        character_positions: torch.Tensor,
    ) -> AlignmentGuidedPrediction:
        """Predict aligned trajectory distributions from input text."""
        encoder_memory = self.encode_text(
            text_tokens=text_tokens,
            text_padding_mask=text_padding_mask,
        )

        return self.predict_aligned_trajectory(
            decoder_inputs=decoder_inputs,
            encoder_memory=encoder_memory,
            text_padding_mask=text_padding_mask,
            trajectory_padding_mask=trajectory_padding_mask,
            character_positions=character_positions,
        )
