
"""Conditional probabilistic handwriting generation model.

The model combines a Transformer encoder-decoder backbone with
a mixture density output head.

All trainable parameters are initialized from scratch.
"""

import torch
from torch import nn

from handwriting_studio.handwriting_transformer import (
    HandwritingTransformer,
)
from handwriting_studio.mixture_density_head import (
    MixtureDensityHead,
    TrajectoryDistribution,
)
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)


class HandwritingModel(nn.Module):
    """Complete conditional autoregressive handwriting model."""

    def __init__(
        self,
        configuration: HandwritingModelConfiguration,
    ) -> None:
        """Initialize the Transformer backbone and probabilistic head."""
        super().__init__()

        self.configuration = configuration

        self.transformer = HandwritingTransformer(
            configuration=configuration,
        )

        self.mixture_density_head = MixtureDensityHead(
            configuration=configuration,
        )

    def encode_text(
        self,
        text_tokens: torch.Tensor,
        text_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode input text for training or repeated inference.

        Returns:
            Encoder memory with shape (B, S, D).
        """
        return self.transformer.encode_text(
            text_tokens=text_tokens,
            text_padding_mask=text_padding_mask,
        )

    def predict_trajectory(
        self,
        decoder_inputs: torch.Tensor,
        encoder_memory: torch.Tensor,
        text_padding_mask: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
    ) -> TrajectoryDistribution:
        """Predict distributions using previously encoded text.

        This interface supports autoregressive inference without
        repeatedly encoding an unchanged input text sequence.
        """
        decoder_representations = (
            self.transformer.decode_trajectory(
                decoder_inputs=decoder_inputs,
                encoder_memory=encoder_memory,
                text_padding_mask=text_padding_mask,
                trajectory_padding_mask=(
                    trajectory_padding_mask
                ),
            )
        )

        return self.mixture_density_head(
            decoder_representations
        )

    def forward(
        self,
        text_tokens: torch.Tensor,
        decoder_inputs: torch.Tensor,
        text_padding_mask: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
    ) -> TrajectoryDistribution:
        """Predict trajectory distributions conditioned on input text."""
        encoder_memory = self.encode_text(
            text_tokens=text_tokens,
            text_padding_mask=text_padding_mask,
        )

        return self.predict_trajectory(
            decoder_inputs=decoder_inputs,
            encoder_memory=encoder_memory,
            text_padding_mask=text_padding_mask,
            trajectory_padding_mask=(
                trajectory_padding_mask
            ),
        )
