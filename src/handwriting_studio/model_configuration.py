
"""Configuration for the conditional handwriting Transformer.

Model dimensions define the architecture used for text encoding,
autoregressive trajectory decoding, and probabilistic pen movement
prediction.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HandwritingModelConfiguration:
    """Architecture configuration for handwriting generation."""

    vocabulary_size: int = 89
    padding_token_id: int = 0

    model_dimension: int = 128

    decoder_input_features: int = 5
    trajectory_target_features: int = 4

    encoder_layers: int = 2
    decoder_layers: int = 3

    attention_heads: int = 4
    feedforward_dimension: int = 512

    dropout_probability: float = 0.1

    maximum_text_length: int = 26
    maximum_trajectory_length: int = 1024

    mixture_components: int = 10

    minimum_log_standard_deviation: float = -5.0
    maximum_log_standard_deviation: float = 3.0

    correlation_limit: float = 0.95

    def __post_init__(self) -> None:
        """Validate architecture dimensions and numerical constraints."""
        positive_integer_fields = {
            "vocabulary_size": self.vocabulary_size,
            "model_dimension": self.model_dimension,
            "decoder_input_features":
                self.decoder_input_features,
            "trajectory_target_features":
                self.trajectory_target_features,
            "encoder_layers": self.encoder_layers,
            "decoder_layers": self.decoder_layers,
            "attention_heads": self.attention_heads,
            "feedforward_dimension":
                self.feedforward_dimension,
            "maximum_text_length":
                self.maximum_text_length,
            "maximum_trajectory_length":
                self.maximum_trajectory_length,
            "mixture_components":
                self.mixture_components,
        }

        for field_name, value in (
            positive_integer_fields.items()
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer"
                )

        if self.vocabulary_size <= 3:
            raise ValueError(
                "Vocabulary must contain character tokens"
            )

        if (
            type(self.padding_token_id) is not int
            or not 0 <= self.padding_token_id
            < self.vocabulary_size
        ):
            raise ValueError(
                "Padding token identifier is invalid"
            )

        if (
            self.model_dimension
            % self.attention_heads
            != 0
        ):
            raise ValueError(
                "Model dimension must be divisible "
                "by the number of attention heads"
            )

        if self.model_dimension % 2 != 0:
            raise ValueError(
                "Model dimension must be even "
                "for sinusoidal positional encoding"
            )

        if self.decoder_input_features != 5:
            raise ValueError(
                "Decoder input must contain five features"
            )

        if self.trajectory_target_features != 4:
            raise ValueError(
                "Trajectory target must contain four features"
            )

        if not (
            0.0 <= self.dropout_probability < 1.0
        ):
            raise ValueError(
                "Dropout probability must be in [0, 1)"
            )

        if self.maximum_text_length < 3:
            raise ValueError(
                "Maximum text length must be at least three"
            )

        if self.maximum_trajectory_length < 2:
            raise ValueError(
                "Maximum trajectory length must be at least two"
            )

        if not (
            math.isfinite(
                self.minimum_log_standard_deviation
            )
            and math.isfinite(
                self.maximum_log_standard_deviation
            )
        ):
            raise ValueError(
                "Log standard deviation bounds must be finite"
            )

        if (
            self.minimum_log_standard_deviation
            >= self.maximum_log_standard_deviation
        ):
            raise ValueError(
                "Log standard deviation bounds are invalid"
            )

        if not 0.0 < self.correlation_limit < 1.0:
            raise ValueError(
                "Correlation limit must be in (0, 1)"
            )

    @property
    def attention_head_dimension(self) -> int:
        """Return the representation dimension per attention head."""
        return (
            self.model_dimension
            // self.attention_heads
        )

    @property
    def output_dimension(self) -> int:
        """Return the probabilistic output head dimension.

        Each bivariate Gaussian mixture component requires:
            One mixture logit.
            Two coordinate means.
            Two log standard deviations.
            One correlation parameter.

        Two additional logits represent stroke termination
        and sequence termination.
        """
        return 6 * self.mixture_components + 2
