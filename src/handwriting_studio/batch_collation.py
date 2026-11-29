
"""Construct dynamically padded handwriting training batches.

Variable-length text and trajectory sequences are combined into
batch-first tensors.

Autoregressive decoder inputs are constructed using teacher forcing.
Padding masks identify positions that must be excluded from attention
and loss calculations.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from handwriting_studio.character_tokenizer import (
    CharacterTokenizer,
)
from handwriting_studio.handwriting_dataset import (
    HandwritingSample,
)


TRAJECTORY_FEATURE_COUNT = 4
DECODER_INPUT_FEATURE_COUNT = 5

SEQUENCE_START_FEATURE_INDEX = 4


@dataclass(frozen=True)
class HandwritingBatch:
    """Dynamically padded text-conditioned handwriting batch.

    All tensors use batch-first dimensions.

    Attributes:
        sample_indices: Original partition sample indices, shape (B,).
        text_tokens: Padded text token identifiers, shape (B, S).
        text_lengths: Original text sequence lengths, shape (B,).
        text_padding_mask: Boolean text padding mask, shape (B, S).
        decoder_inputs: Shifted trajectory features, shape (B, T, 5).
        trajectory_targets: Ground-truth features, shape (B, T, 4).
        trajectory_lengths: Original trajectory lengths, shape (B,).
        trajectory_padding_mask: Boolean trajectory padding mask,
            shape (B, T).

    Boolean mask values are True for padded positions and False
    for valid sequence positions.
    """

    sample_indices: torch.Tensor
    text_tokens: torch.Tensor
    text_lengths: torch.Tensor
    text_padding_mask: torch.Tensor

    decoder_inputs: torch.Tensor
    trajectory_targets: torch.Tensor
    trajectory_lengths: torch.Tensor
    trajectory_padding_mask: torch.Tensor

    @property
    def batch_size(self) -> int:
        """Return the number of samples in the batch."""
        return self.text_tokens.shape[0]

    @property
    def valid_trajectory_mask(self) -> torch.Tensor:
        """Return a mask identifying valid loss calculation positions."""
        return ~self.trajectory_padding_mask

    def to(
        self,
        device: torch.device | str,
        non_blocking: bool = False,
    ) -> "HandwritingBatch":
        """Transfer all batch tensors to the specified device."""
        return HandwritingBatch(
            sample_indices=self.sample_indices.to(
                device,
                non_blocking=non_blocking,
            ),
            text_tokens=self.text_tokens.to(
                device,
                non_blocking=non_blocking,
            ),
            text_lengths=self.text_lengths.to(
                device,
                non_blocking=non_blocking,
            ),
            text_padding_mask=self.text_padding_mask.to(
                device,
                non_blocking=non_blocking,
            ),
            decoder_inputs=self.decoder_inputs.to(
                device,
                non_blocking=non_blocking,
            ),
            trajectory_targets=self.trajectory_targets.to(
                device,
                non_blocking=non_blocking,
            ),
            trajectory_lengths=self.trajectory_lengths.to(
                device,
                non_blocking=non_blocking,
            ),
            trajectory_padding_mask=(
                self.trajectory_padding_mask.to(
                    device,
                    non_blocking=non_blocking,
                )
            ),
        )


def validate_sample(
    sample: HandwritingSample,
) -> None:
    """Validate sample properties required for batch construction."""
    text_tokens = sample.text_tokens
    trajectory = sample.trajectory_features

    if (
        text_tokens.ndim != 1
        or text_tokens.dtype != torch.int64
        or len(text_tokens) < 3
    ):
        raise ValueError(
            "Text tokens must be a one-dimensional Int64 tensor "
            "with at least three tokens"
        )

    if (
        text_tokens[0].item()
        != CharacterTokenizer.BOS_TOKEN_ID
        or text_tokens[-1].item()
        != CharacterTokenizer.EOS_TOKEN_ID
    ):
        raise ValueError(
            "Text sequence boundaries are invalid"
        )

    if torch.any(
        text_tokens[1:-1]
        < CharacterTokenizer.CHARACTER_TOKEN_OFFSET
    ):
        raise ValueError(
            "Text sequence contains unexpected special tokens"
        )

    if (
        trajectory.ndim != 2
        or trajectory.shape[1] != TRAJECTORY_FEATURE_COUNT
        or trajectory.dtype != torch.float32
        or len(trajectory) < 2
    ):
        raise ValueError(
            "Trajectory must be a Float32 tensor with shape "
            "(number_of_points, 4)"
        )

    if not torch.isfinite(trajectory).all():
        raise ValueError(
            "Trajectory contains nonfinite values"
        )

    termination_features = trajectory[:, 2:]

    if not torch.all(
        (termination_features == 0)
        | (termination_features == 1)
    ):
        raise ValueError(
            "Trajectory termination indicators must be binary"
        )

    if (
        torch.any(trajectory[:-1, 3] != 0)
        or trajectory[-1, 3].item() != 1
        or trajectory[-1, 2].item() != 1
    ):
        raise ValueError(
            "Trajectory sequence termination is invalid"
        )

    if (
        text_tokens.device.type != "cpu"
        or trajectory.device.type != "cpu"
    ):
        raise ValueError(
            "Samples must contain CPU tensors before collation"
        )


def collate_handwriting_samples(
    samples: Sequence[HandwritingSample],
) -> HandwritingBatch:
    """Construct a dynamically padded handwriting batch.

    Args:
        samples: Collection of variable-length handwriting samples.

    Returns:
        Batch containing padded text, trajectory targets,
        shifted decoder inputs, sequence lengths, and padding masks.

    Raises:
        ValueError: If no samples are supplied or sample
            validation fails.
    """
    if not samples:
        raise ValueError(
            "Cannot collate an empty sample collection"
        )

    for sample in samples:
        validate_sample(sample)

    batch_size = len(samples)

    sample_indices = torch.tensor(
        [
            sample.sample_index
            for sample in samples
        ],
        dtype=torch.int64,
    )

    text_lengths = torch.tensor(
        [
            len(sample.text_tokens)
            for sample in samples
        ],
        dtype=torch.int64,
    )

    trajectory_lengths = torch.tensor(
        [
            len(sample.trajectory_features)
            for sample in samples
        ],
        dtype=torch.int64,
    )

    maximum_text_length = int(
        text_lengths.max().item()
    )

    maximum_trajectory_length = int(
        trajectory_lengths.max().item()
    )

    text_tokens = torch.full(
        (batch_size, maximum_text_length),
        fill_value=CharacterTokenizer.PAD_TOKEN_ID,
        dtype=torch.int64,
    )

    trajectory_targets = torch.zeros(
        (
            batch_size,
            maximum_trajectory_length,
            TRAJECTORY_FEATURE_COUNT,
        ),
        dtype=torch.float32,
    )

    decoder_inputs = torch.zeros(
        (
            batch_size,
            maximum_trajectory_length,
            DECODER_INPUT_FEATURE_COUNT,
        ),
        dtype=torch.float32,
    )

    # Initialize masks with all positions marked as padding.
    text_padding_mask = torch.ones(
        (batch_size, maximum_text_length),
        dtype=torch.bool,
    )

    trajectory_padding_mask = torch.ones(
        (batch_size, maximum_trajectory_length),
        dtype=torch.bool,
    )

    for batch_index, sample in enumerate(samples):
        text_length = len(sample.text_tokens)

        trajectory_length = len(
            sample.trajectory_features
        )

        # Copy text tokens and identify valid positions.
        text_tokens[
            batch_index,
            :text_length,
        ] = sample.text_tokens

        text_padding_mask[
            batch_index,
            :text_length,
        ] = False

        # Copy unshifted ground-truth trajectory targets.
        trajectory_targets[
            batch_index,
            :trajectory_length,
        ] = sample.trajectory_features

        trajectory_padding_mask[
            batch_index,
            :trajectory_length,
        ] = False

        # Introduce a dedicated sequence-start input.
        decoder_inputs[
            batch_index,
            0,
            SEQUENCE_START_FEATURE_INDEX,
        ] = 1.0

        # Shift the ground-truth sequence by one position.
        # The final target point is intentionally excluded.
        decoder_inputs[
            batch_index,
            1:trajectory_length,
            :TRAJECTORY_FEATURE_COUNT,
        ] = sample.trajectory_features[:-1]

    return HandwritingBatch(
        sample_indices=sample_indices,
        text_tokens=text_tokens,
        text_lengths=text_lengths,
        text_padding_mask=text_padding_mask,
        decoder_inputs=decoder_inputs,
        trajectory_targets=trajectory_targets,
        trajectory_lengths=trajectory_lengths,
        trajectory_padding_mask=trajectory_padding_mask,
    )
