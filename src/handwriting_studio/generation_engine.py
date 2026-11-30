
"""Autoregressive handwriting trajectory generation.

Generates trajectories conditioned on input text using the trained
Transformer and probabilistic trajectory sampler. Ground-truth
trajectory information is not used during generation.
"""

import time
from dataclasses import dataclass
from typing import Literal

import torch

from handwriting_studio.character_tokenizer import CharacterTokenizer
from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.handwriting_model import HandwritingModel
from handwriting_studio.trajectory_sampling import (
    sample_trajectory_point,
)


TerminationReason = Literal[
    "sequence_end",
    "maximum_points_reached",
]


@dataclass(frozen=True)
class GenerationResult:
    """Generated trajectory and associated execution metadata."""

    text: str

    trajectory_features: torch.Tensor

    configuration: GenerationConfiguration

    termination_reason: TerminationReason

    elapsed_seconds: float

    @property
    def completed(self) -> bool:
        """Indicate whether generation terminated naturally."""
        return self.termination_reason == "sequence_end"

    @property
    def number_of_points(self) -> int:
        """Return the generated trajectory length."""
        return self.trajectory_features.shape[0]

    @property
    def number_of_stroke_endings(self) -> int:
        """Return the number of predicted stroke endings."""
        return int(
            self.trajectory_features[:, 2].sum().item()
        )

    @property
    def points_per_second(self) -> float:
        """Return the observed trajectory generation throughput."""
        return self.number_of_points / self.elapsed_seconds


class HandwritingGenerator:
    """Generate handwriting trajectories from validated input text."""

    def __init__(
        self,
        model: HandwritingModel,
        tokenizer: CharacterTokenizer,
    ) -> None:
        """Initialize the generator with a model and tokenizer."""
        self.model = model
        self.tokenizer = tokenizer

        if (
            tokenizer.vocabulary_size
            != model.configuration.vocabulary_size
        ):
            raise ValueError(
                "Tokenizer vocabulary does not match "
                "the model configuration"
            )

        if (
            tokenizer.PAD_TOKEN_ID
            != model.configuration.padding_token_id
        ):
            raise ValueError(
                "Tokenizer padding token does not match "
                "the model configuration"
            )

    @property
    def device(self) -> torch.device:
        """Return the model execution device."""
        return next(self.model.parameters()).device

    def validate_text(self, text: str) -> list[int]:
        """Validate input text and return encoded character tokens."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        if not text.strip():
            raise ValueError(
                "Input text must contain non-whitespace characters"
            )

        unsupported = self.tokenizer.unsupported_characters(
            text
        )

        if unsupported:
            raise ValueError(
                f"Unsupported characters: {unsupported!r}"
            )

        token_ids = self.tokenizer.encode(text)

        if (
            len(token_ids)
            > self.model.configuration.maximum_text_length
        ):
            raise ValueError(
                "Input text exceeds the model's "
                "maximum text sequence length"
            )

        return token_ids

    @torch.no_grad()
    def generate(
        self,
        text: str,
        configuration: GenerationConfiguration = (
            GenerationConfiguration()
        ),
    ) -> GenerationResult:
        """Generate a new handwriting trajectory.

        Args:
            text: Supported input text.
            configuration: Sampling, seed, and termination controls.

        Returns:
            Generated Float32 trajectory features with shape (T, 4)
            on the CPU, together with generation metadata.
        """
        token_ids = self.validate_text(text)

        if (
            configuration.maximum_points
            > self.model.configuration.maximum_trajectory_length
        ):
            raise ValueError(
                "Maximum generation points exceed "
                "the model's trajectory capacity"
            )

        device = self.device

        random_generator = torch.Generator(
            device="cpu"
        ).manual_seed(configuration.random_seed)

        text_tokens = torch.tensor(
            [token_ids],
            dtype=torch.int64,
            device=device,
        )

        text_padding_mask = torch.zeros_like(
            text_tokens,
            dtype=torch.bool,
        )

        # Allocate the complete decoder input buffer once.
        # Only the generated prefix is supplied at each step.
        decoder_inputs = torch.zeros(
            1,
            configuration.maximum_points,
            self.model.configuration.decoder_input_features,
            dtype=torch.float32,
            device=device,
        )

        # The first decoder position is the sequence-start token.
        decoder_inputs[0, 0, 4] = 1.0

        trajectory_padding_mask = torch.zeros(
            1,
            configuration.maximum_points,
            dtype=torch.bool,
            device=device,
        )

        generated_points = torch.empty(
            configuration.maximum_points,
            4,
            dtype=torch.float32,
            device="cpu",
        )

        termination_reason: TerminationReason = (
            "maximum_points_reached"
        )

        number_of_points = 0

        previous_training_mode = self.model.training

        self.model.eval()

        start_time = time.perf_counter()

        try:
            # The text encoder is executed once per generation.
            encoder_memory = self.model.encode_text(
                text_tokens=text_tokens,
                text_padding_mask=text_padding_mask,
            )

            for point_index in range(
                configuration.maximum_points
            ):
                prefix_length = point_index + 1

                distribution = self.model.predict_trajectory(
                    decoder_inputs=(
                        decoder_inputs[:, :prefix_length]
                    ),
                    encoder_memory=encoder_memory,
                    text_padding_mask=text_padding_mask,
                    trajectory_padding_mask=(
                        trajectory_padding_mask[
                            :, :prefix_length
                        ]
                    ),
                )

                point = sample_trajectory_point(
                    distribution=distribution,
                    configuration=configuration,
                    random_generator=random_generator,
                    point_index=point_index,
                )

                generated_points[point_index] = point

                number_of_points += 1

                if point[3].item() == 1.0:
                    termination_reason = "sequence_end"
                    break

                # Feed the generated point into the next decoder
                # position, retaining a zero sequence-start flag.
                if (
                    prefix_length
                    < configuration.maximum_points
                ):
                    decoder_inputs[
                        0, prefix_length, :4
                    ] = point.to(device)

        finally:
            # Preserve the model's original execution mode.
            self.model.train(previous_training_mode)

        elapsed_seconds = (
            time.perf_counter() - start_time
        )

        trajectory_features = (
            generated_points[:number_of_points].clone()
        )

        if not torch.isfinite(
            trajectory_features
        ).all().item():
            raise FloatingPointError(
                "Generated trajectory contains nonfinite values"
            )

        return GenerationResult(
            text=text,
            trajectory_features=trajectory_features,
            configuration=configuration,
            termination_reason=termination_reason,
            elapsed_seconds=elapsed_seconds,
        )
