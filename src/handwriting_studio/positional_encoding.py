
"""Sinusoidal positional encoding for handwriting Transformers.

Fixed sine and cosine representations introduce sequence position
information into character embeddings and trajectory projections.

The encoding matrix is registered as a non-trainable PyTorch buffer.
"""

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """Add fixed positional information to batch-first representations.

    Input shape:
        (batch_size, sequence_length, model_dimension)

    Output shape:
        (batch_size, sequence_length, model_dimension)
    """

    def __init__(
        self,
        model_dimension: int,
        maximum_sequence_length: int,
        dropout_probability: float = 0.1,
    ) -> None:
        """Initialize the fixed sinusoidal encoding matrix.

        Args:
            model_dimension: Representation dimension.
            maximum_sequence_length: Maximum supported positions.
            dropout_probability: Dropout applied after adding
                positional information.

        Raises:
            ValueError: If dimensions or dropout are invalid.
        """
        super().__init__()

        if (
            type(model_dimension) is not int
            or model_dimension <= 0
            or model_dimension % 2 != 0
        ):
            raise ValueError(
                "Model dimension must be a positive even integer"
            )

        if (
            type(maximum_sequence_length) is not int
            or maximum_sequence_length <= 0
        ):
            raise ValueError(
                "Maximum sequence length must be a positive integer"
            )

        if not 0.0 <= dropout_probability < 1.0:
            raise ValueError(
                "Dropout probability must be in [0, 1)"
            )

        self.model_dimension = model_dimension

        self.maximum_sequence_length = (
            maximum_sequence_length
        )

        self.dropout = nn.Dropout(
            dropout_probability
        )

        # Shape: (maximum_sequence_length, 1).
        positions = torch.arange(
            maximum_sequence_length,
            dtype=torch.float32,
        ).unsqueeze(1)

        # Shape: (model_dimension / 2,).
        frequency_indices = torch.arange(
            0,
            model_dimension,
            2,
            dtype=torch.float32,
        )

        inverse_frequencies = torch.exp(
            frequency_indices
            * (-math.log(10000.0) / model_dimension)
        )

        # Shape:
        # (maximum_sequence_length, model_dimension / 2).
        position_angles = (
            positions * inverse_frequencies
        )

        encoding = torch.zeros(
            maximum_sequence_length,
            model_dimension,
            dtype=torch.float32,
        )

        # Even dimensions use sine.
        encoding[:, 0::2] = torch.sin(
            position_angles
        )

        # Odd dimensions use cosine.
        encoding[:, 1::2] = torch.cos(
            position_angles
        )

        # Shape: (1, maximum_sequence_length, model_dimension).
        # The leading dimension supports batch broadcasting.
        self.register_buffer(
            "encoding",
            encoding.unsqueeze(0),
            persistent=False,
        )

    def forward(
        self,
        representations: torch.Tensor,
    ) -> torch.Tensor:
        """Add positional information to sequence representations.

        Args:
            representations: Floating-point tensor with shape
                (batch_size, sequence_length, model_dimension).

        Returns:
            Position-aware representations with unchanged shape.

        Raises:
            ValueError: If input dimensions or sequence length
                are incompatible with the encoding configuration.
        """
        if representations.ndim != 3:
            raise ValueError(
                "Representations must be a three-dimensional tensor"
            )

        if (
            representations.shape[-1]
            != self.model_dimension
        ):
            raise ValueError(
                "Representation dimension does not match "
                "the positional encoding dimension"
            )

        if not representations.is_floating_point():
            raise ValueError(
                "Representations must use a floating-point data type"
            )

        sequence_length = representations.shape[1]

        if sequence_length == 0:
            raise ValueError(
                "Sequence length must be positive"
            )

        if (
            sequence_length
            > self.maximum_sequence_length
        ):
            raise ValueError(
                "Sequence length exceeds positional encoding capacity"
            )

        positional_values = self.encoding[
            :, :sequence_length
        ].to(dtype=representations.dtype)

        position_aware_representations = (
            representations + positional_values
        )

        return self.dropout(
            position_aware_representations
        )
