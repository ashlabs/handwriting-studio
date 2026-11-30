
"""Autoregressive handwriting generation with explicit character progression."""

import math
import time
from dataclasses import dataclass

import torch

from handwriting_studio.alignment_guided_model import (
    AlignmentGuidedHandwritingModel,
)
from handwriting_studio.character_tokenizer import (
    CharacterTokenizer,
)
from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.generation_engine import (
    GenerationResult,
    HandwritingGenerator,
)
from handwriting_studio.trajectory_sampling import (
    sample_trajectory_point,
)


@dataclass(frozen=True)
class AlignmentGenerationConfiguration(
    GenerationConfiguration
):
    """Configure sampling and character progression."""

    stroke_end_threshold: float = 0.65
    character_completion_threshold: float = 0.65

    def __post_init__(self) -> None:
        """Validate trajectory and character generation settings."""
        super().__post_init__()

        if (
            not math.isfinite(
                self.character_completion_threshold
            )
            or not (
                0 < self.character_completion_threshold < 1
            )
        ):
            raise ValueError(
                "Character completion threshold "
                "must be between zero and one"
            )


@dataclass(frozen=True)
class AlignmentGenerationResult:
    """Generated handwriting and character progression evidence."""

    generation: GenerationResult
    character_positions: torch.Tensor
    completed_character_positions: tuple[int, ...]
    expected_character_count: int

    @property
    def completed_character_count(self) -> int:
        """Return the number of completed character positions."""
        return len(self.completed_character_positions)

    @property
    def character_progression_complete(self) -> bool:
        """Indicate whether all drawable positions were completed."""
        return (
            self.completed_character_count
            == self.expected_character_count
        )


class AlignmentGuidedHandwritingGenerator:
    """Generate handwriting using explicit character conditioning."""

    def __init__(
        self,
        model: AlignmentGuidedHandwritingModel,
        tokenizer: CharacterTokenizer,
    ) -> None:
        """Initialize the model and shared text validation."""
        self.model = model
        self.tokenizer = tokenizer

        self.text_validator = HandwritingGenerator(
            model=model,
            tokenizer=tokenizer,
        )

    @property
    def device(self) -> torch.device:
        """Return the model execution device."""
        return next(self.model.parameters()).device

    @torch.no_grad()
    def generate(
        self,
        text: str,
        configuration: AlignmentGenerationConfiguration = (
            AlignmentGenerationConfiguration()
        ),
    ) -> AlignmentGenerationResult:
        """Generate trajectory points and advance drawable characters."""
        self.text_validator.validate_text(text)

        if (
            configuration.maximum_points
            > self.model.configuration.maximum_trajectory_length
        ):
            raise ValueError(
                "Generation length exceeds model capacity"
            )

        # Character positions include the BOS token offset.
        drawable_positions = [
            index + 1
            for index, character in enumerate(text)
            if not character.isspace()
        ]

        if not drawable_positions:
            raise ValueError(
                "Text must contain drawable characters"
            )

        if configuration.maximum_points < len(
            drawable_positions
        ):
            raise ValueError(
                "Maximum points must accommodate all characters"
            )

        device = self.device

        random_generator = torch.Generator(
            device="cpu"
        ).manual_seed(configuration.random_seed)

        text_tokens = torch.tensor(
            [self.tokenizer.encode(text)],
            dtype=torch.int64,
            device=device,
        )

        text_padding_mask = torch.zeros_like(
            text_tokens,
            dtype=torch.bool,
        )

        decoder_inputs = torch.zeros(
            1,
            configuration.maximum_points,
            5,
            dtype=torch.float32,
            device=device,
        )

        decoder_inputs[0, 0, 4] = 1.0

        character_positions = torch.zeros(
            1,
            configuration.maximum_points,
            dtype=torch.int64,
            device=device,
        )

        trajectory_padding_mask = torch.zeros(
            1,
            configuration.maximum_points,
            dtype=torch.bool,
            device=device,
        )

        generated_points: list[torch.Tensor] = []
        generated_positions: list[int] = []
        completed_positions: list[int] = []

        current_character_index = 0

        termination_reason = "maximum_points_reached"

        previous_training_mode = self.model.training

        start_time = time.perf_counter()

        self.model.eval()

        try:
            encoder_memory = self.model.encode_text(
                text_tokens=text_tokens,
                text_padding_mask=text_padding_mask,
            )

            for point_index in range(
                configuration.maximum_points
            ):
                current_position = drawable_positions[
                    current_character_index
                ]

                character_positions[
                    0, point_index
                ] = current_position

                prefix_length = point_index + 1

                prediction = (
                    self.model.predict_aligned_trajectory(
                        decoder_inputs=decoder_inputs[
                            :, :prefix_length
                        ],
                        encoder_memory=encoder_memory,
                        text_padding_mask=text_padding_mask,
                        trajectory_padding_mask=(
                            trajectory_padding_mask[
                                :, :prefix_length
                            ]
                        ),
                        character_positions=character_positions[
                            :, :prefix_length
                        ],
                    )
                )

                point = sample_trajectory_point(
                    distribution=prediction.trajectory,
                    configuration=configuration,
                    random_generator=random_generator,
                    point_index=point_index,
                )

                # Character progression controls sequence
                # termination in the alignment-guided model.
                #
                # Restore the independently predicted stroke
                # flag because the shared sampler may force
                # stroke termination when predicting sequence end.
                stroke_probability = (
                    prediction.trajectory
                    .stroke_end_probabilities[0, -1]
                    .item()
                )

                point[2] = float(
                    stroke_probability
                    >= configuration.stroke_end_threshold
                )

                point[3] = 0.0

                completion_probability = (
                    prediction
                    .character_completion_probabilities[0, -1]
                    .item()
                )

                if not (
                    math.isfinite(stroke_probability)
                    and math.isfinite(completion_probability)
                ):
                    raise ValueError(
                        "Nonfinite termination probability"
                    )

                character_complete = (
                    completion_probability
                    >= configuration.character_completion_threshold
                )

                final_character = (
                    current_character_index
                    == len(drawable_positions) - 1
                )

                # Preserve the minimum sequence length.
                if (
                    final_character
                    and prefix_length
                    < configuration.minimum_points
                ):
                    character_complete = False

                if character_complete:
                    completed_positions.append(
                        current_position
                    )

                    if final_character:
                        point[2] = 1.0
                        point[3] = 1.0

                        termination_reason = (
                            "sequence_end"
                        )
                    else:
                        current_character_index += 1

                if not torch.isfinite(point).all():
                    raise ValueError(
                        "Generated trajectory contains nonfinite values"
                    )

                generated_points.append(point)
                generated_positions.append(current_position)

                if termination_reason == "sequence_end":
                    break

                if (
                    prefix_length
                    < configuration.maximum_points
                ):
                    decoder_inputs[
                        0, prefix_length, :4
                    ] = point.to(device)

        finally:
            self.model.train(previous_training_mode)

        elapsed_seconds = (
            time.perf_counter() - start_time
        )

        generation = GenerationResult(
            text=text,
            trajectory_features=torch.stack(
                generated_points
            ),
            configuration=configuration,
            termination_reason=termination_reason,
            elapsed_seconds=elapsed_seconds,
        )

        return AlignmentGenerationResult(
            generation=generation,
            character_positions=torch.tensor(
                generated_positions,
                dtype=torch.int64,
            ),
            completed_character_positions=tuple(
                completed_positions
            ),
            expected_character_count=len(
                drawable_positions
            ),
        )
