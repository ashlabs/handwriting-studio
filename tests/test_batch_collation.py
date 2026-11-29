
"""Tests for dynamic padding and autoregressive batch construction."""

from dataclasses import replace

import pytest
import torch

from handwriting_studio.batch_collation import (
    HandwritingBatch,
    collate_handwriting_samples,
)
from handwriting_studio.handwriting_dataset import (
    HandwritingSample,
)


@pytest.fixture
def samples() -> list[HandwritingSample]:
    """Provide handwriting samples of different sequence lengths."""
    return [
        HandwritingSample(
            sample_index=7,
            text_tokens=torch.tensor(
                [1, 3, 4, 2],
                dtype=torch.int64,
            ),
            trajectory_features=torch.tensor(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, 2.0, 1.0, 0.0],
                    [3.0, 4.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                dtype=torch.float32,
            ),
        ),
        HandwritingSample(
            sample_index=12,
            text_tokens=torch.tensor(
                [1, 5, 2],
                dtype=torch.int64,
            ),
            trajectory_features=torch.tensor(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [2.0, 3.0, 1.0, 1.0],
                ],
                dtype=torch.float32,
            ),
        ),
    ]


@pytest.fixture
def batch(
    samples: list[HandwritingSample],
) -> HandwritingBatch:
    """Construct a controlled dynamically padded batch."""
    return collate_handwriting_samples(samples)


def test_batch_size(batch: HandwritingBatch) -> None:
    """Return the number of samples."""
    assert batch.batch_size == 2


def test_sample_indices(
    batch: HandwritingBatch,
) -> None:
    """Preserve sample identifiers and ordering."""
    assert batch.sample_indices.tolist() == [7, 12]


def test_dynamic_text_padding(
    batch: HandwritingBatch,
) -> None:
    """Pad text to the longest sequence in the batch."""
    assert batch.text_tokens.shape == (2, 4)

    assert batch.text_tokens.tolist() == [
        [1, 3, 4, 2],
        [1, 5, 2, 0],
    ]


def test_dynamic_trajectory_padding(
    batch: HandwritingBatch,
) -> None:
    """Pad trajectories to the longest sequence in the batch."""
    assert batch.trajectory_targets.shape == (
        2, 4, 4
    )

    assert batch.decoder_inputs.shape == (
        2, 4, 5
    )


def test_sequence_lengths(
    batch: HandwritingBatch,
) -> None:
    """Preserve original sequence lengths."""
    assert batch.text_lengths.tolist() == [4, 3]

    assert batch.trajectory_lengths.tolist() == [
        4, 2
    ]


def test_text_padding_mask(
    batch: HandwritingBatch,
) -> None:
    """Mark only padded text positions as blocked."""
    assert batch.text_padding_mask.tolist() == [
        [False, False, False, False],
        [False, False, False, True],
    ]


def test_trajectory_padding_mask(
    batch: HandwritingBatch,
) -> None:
    """Mark only padded trajectory positions as blocked."""
    assert batch.trajectory_padding_mask.tolist() == [
        [False, False, False, False],
        [False, False, True, True],
    ]


def test_valid_trajectory_mask(
    batch: HandwritingBatch,
) -> None:
    """Identify all positions contributing to training loss."""
    assert batch.valid_trajectory_mask.tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]

    assert (
        batch.valid_trajectory_mask.sum().item()
        == 6
    )


def test_trajectory_target_preservation(
    batch: HandwritingBatch,
    samples: list[HandwritingSample],
) -> None:
    """Preserve ground-truth trajectory features."""
    for index, sample in enumerate(samples):
        trajectory_length = len(
            sample.trajectory_features
        )

        assert torch.equal(
            batch.trajectory_targets[
                index, :trajectory_length
            ],
            sample.trajectory_features,
        )


def test_sequence_start_representation(
    batch: HandwritingBatch,
) -> None:
    """Introduce a dedicated initial decoder input."""
    expected_start = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 1.0]
    )

    for decoder_sequence in batch.decoder_inputs:
        assert torch.equal(
            decoder_sequence[0],
            expected_start,
        )

    assert torch.all(
        batch.decoder_inputs[:, 1:, 4] == 0
    )


def test_teacher_forcing_alignment(
    batch: HandwritingBatch,
    samples: list[HandwritingSample],
) -> None:
    """Shift ground-truth trajectories by exactly one position."""
    for index, sample in enumerate(samples):
        trajectory_length = len(
            sample.trajectory_features
        )

        assert torch.equal(
            batch.decoder_inputs[
                index,
                1:trajectory_length,
                :4,
            ],
            sample.trajectory_features[:-1],
        )


def test_final_target_is_not_decoder_input(
    batch: HandwritingBatch,
) -> None:
    """Exclude sequence-ending targets from decoder inputs."""
    assert torch.all(
        batch.decoder_inputs[:, :, 3] == 0
    )

    assert (
        batch.trajectory_targets[:, :, 3]
        .sum()
        .item()
        == 2
    )


def test_zero_padding(
    batch: HandwritingBatch,
) -> None:
    """Use zero values at padded trajectory positions."""
    assert torch.all(
        batch.trajectory_targets[1, 2:] == 0
    )

    assert torch.all(
        batch.decoder_inputs[1, 2:] == 0
    )


def test_batch_data_types(
    batch: HandwritingBatch,
) -> None:
    """Preserve integer, floating-point, and Boolean data types."""
    assert batch.sample_indices.dtype == torch.int64
    assert batch.text_tokens.dtype == torch.int64
    assert batch.text_lengths.dtype == torch.int64

    assert (
        batch.trajectory_lengths.dtype
        == torch.int64
    )

    assert (
        batch.decoder_inputs.dtype
        == torch.float32
    )

    assert (
        batch.trajectory_targets.dtype
        == torch.float32
    )

    assert batch.text_padding_mask.dtype == torch.bool

    assert (
        batch.trajectory_padding_mask.dtype
        == torch.bool
    )


def test_single_sample_batch(
    samples: list[HandwritingSample],
) -> None:
    """Support a batch containing only one sample."""
    batch = collate_handwriting_samples(
        [samples[0]]
    )

    assert batch.batch_size == 1
    assert not batch.text_padding_mask.any()
    assert not batch.trajectory_padding_mask.any()


def test_source_samples_are_preserved(
    samples: list[HandwritingSample],
) -> None:
    """Avoid modifying original sample tensors."""
    original_tokens = samples[0].text_tokens.clone()

    original_features = (
        samples[0].trajectory_features.clone()
    )

    collate_handwriting_samples(samples)

    assert torch.equal(
        samples[0].text_tokens,
        original_tokens,
    )

    assert torch.equal(
        samples[0].trajectory_features,
        original_features,
    )


def test_cpu_device_transfer(
    batch: HandwritingBatch,
) -> None:
    """Preserve tensors when transferring the batch to CPU."""
    transferred_batch = batch.to("cpu")

    for field_name in batch.__dataclass_fields__:
        original_tensor = getattr(batch, field_name)

        transferred_tensor = getattr(
            transferred_batch,
            field_name,
        )

        assert transferred_tensor.device.type == "cpu"

        assert torch.equal(
            original_tensor,
            transferred_tensor,
        )


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS device is unavailable",
)
def test_mps_device_transfer(
    batch: HandwritingBatch,
) -> None:
    """Preserve all batch tensors during MPS transfer."""
    transferred_batch = batch.to("mps")

    for field_name in batch.__dataclass_fields__:
        original_tensor = getattr(batch, field_name)

        transferred_tensor = getattr(
            transferred_batch,
            field_name,
        )

        assert transferred_tensor.device.type == "mps"

        assert (
            original_tensor.dtype
            == transferred_tensor.dtype
        )

        assert torch.equal(
            original_tensor,
            transferred_tensor.cpu(),
        )


def test_reject_empty_batch() -> None:
    """Reject an empty sample collection."""
    with pytest.raises(
        ValueError,
        match="empty sample collection",
    ):
        collate_handwriting_samples([])


def test_reject_invalid_text_boundaries(
    samples: list[HandwritingSample],
) -> None:
    """Reject text without valid boundary tokens."""
    invalid_sample = replace(
        samples[0],
        text_tokens=torch.tensor(
            [3, 4, 5, 2],
            dtype=torch.int64,
        ),
    )

    with pytest.raises(
        ValueError,
        match="boundaries are invalid",
    ):
        collate_handwriting_samples(
            [invalid_sample]
        )


def test_reject_internal_padding_token(
    samples: list[HandwritingSample],
) -> None:
    """Reject special tokens within character sequences."""
    invalid_sample = replace(
        samples[0],
        text_tokens=torch.tensor(
            [1, 0, 4, 2],
            dtype=torch.int64,
        ),
    )

    with pytest.raises(
        ValueError,
        match="unexpected special tokens",
    ):
        collate_handwriting_samples(
            [invalid_sample]
        )


def test_reject_invalid_trajectory_shape(
    samples: list[HandwritingSample],
) -> None:
    """Reject trajectories with incompatible feature dimensions."""
    invalid_sample = replace(
        samples[0],
        trajectory_features=torch.zeros(
            (4, 3),
            dtype=torch.float32,
        ),
    )

    with pytest.raises(
        ValueError,
        match="Trajectory must be",
    ):
        collate_handwriting_samples(
            [invalid_sample]
        )


def test_reject_nonfinite_trajectory(
    samples: list[HandwritingSample],
) -> None:
    """Reject nonfinite trajectory coordinates."""
    samples[0].trajectory_features[0, 0] = (
        float("nan")
    )

    with pytest.raises(
        ValueError,
        match="nonfinite values",
    ):
        collate_handwriting_samples(samples)


def test_reject_nonbinary_termination(
    samples: list[HandwritingSample],
) -> None:
    """Reject nonbinary termination features."""
    samples[0].trajectory_features[0, 2] = 0.5

    with pytest.raises(
        ValueError,
        match="must be binary",
    ):
        collate_handwriting_samples(samples)


def test_reject_premature_sequence_termination(
    samples: list[HandwritingSample],
) -> None:
    """Reject sequence-ending indicators before the final point."""
    samples[0].trajectory_features[0, 3] = 1

    with pytest.raises(
        ValueError,
        match="sequence termination is invalid",
    ):
        collate_handwriting_samples(samples)
