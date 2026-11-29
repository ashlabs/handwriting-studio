
"""Tests for reproducible length-aware handwriting batch sampling."""

import random
from collections import Counter

import pytest

from handwriting_studio.length_aware_batch_sampler import (
    LengthAwareBatchSampler,
)


@pytest.fixture
def sequence_lengths() -> list[int]:
    """Provide controlled variable-length sequences."""
    return [
        50 + index * 7
        for index in range(103)
    ]


@pytest.fixture
def sampler(
    sequence_lengths: list[int],
) -> LengthAwareBatchSampler:
    """Provide a reproducible sampler with incomplete final batches."""
    return LengthAwareBatchSampler(
        sequence_lengths=sequence_lengths,
        batch_size=8,
        bucket_size_multiplier=4,
        random_seed=42,
        drop_last=False,
    )


def test_complete_sample_coverage(
    sampler: LengthAwareBatchSampler,
    sequence_lengths: list[int],
) -> None:
    """Include every sample exactly once."""
    indices = [
        index
        for batch in sampler
        for index in batch
    ]

    assert Counter(indices) == Counter(
        range(len(sequence_lengths))
    )


def test_batch_count(
    sampler: LengthAwareBatchSampler,
) -> None:
    """Report the correct number of generated batches."""
    batches = list(sampler)

    assert len(batches) == len(sampler)
    assert len(batches) == 13


def test_valid_batch_sizes(
    sampler: LengthAwareBatchSampler,
) -> None:
    """Produce nonempty batches within the configured size."""
    assert all(
        0 < len(batch) <= 8
        for batch in sampler
    )


def test_incomplete_batch_is_retained(
    sampler: LengthAwareBatchSampler,
) -> None:
    """Retain the incomplete final batch when requested."""
    batch_sizes = sorted(
        len(batch)
        for batch in sampler
    )

    assert batch_sizes == [7] + [8] * 12


def test_drop_incomplete_batch(
    sequence_lengths: list[int],
) -> None:
    """Exclude only the incomplete final batch."""
    sampler = LengthAwareBatchSampler(
        sequence_lengths=sequence_lengths,
        batch_size=8,
        bucket_size_multiplier=4,
        drop_last=True,
    )

    batches = list(sampler)

    indices = [
        index
        for batch in batches
        for index in batch
    ]

    assert len(batches) == 12
    assert len(batches) == len(sampler)
    assert len(indices) == 96
    assert len(set(indices)) == 96

    assert all(
        len(batch) == 8
        for batch in batches
    )


def test_deterministic_sampling(
    sampler: LengthAwareBatchSampler,
) -> None:
    """Produce identical ordering within the same epoch."""
    assert list(sampler) == list(sampler)


def test_independent_sampler_reproducibility(
    sequence_lengths: list[int],
) -> None:
    """Produce identical batches from equivalent configurations."""
    first_sampler = LengthAwareBatchSampler(
        sequence_lengths,
        batch_size=8,
        random_seed=42,
    )

    second_sampler = LengthAwareBatchSampler(
        sequence_lengths,
        batch_size=8,
        random_seed=42,
    )

    assert list(first_sampler) == list(
        second_sampler
    )


def test_epoch_randomization(
    sampler: LengthAwareBatchSampler,
) -> None:
    """Change sample ordering between epochs."""
    first_epoch = list(sampler)

    sampler.set_epoch(1)

    second_epoch = list(sampler)

    assert first_epoch != second_epoch


def test_epoch_reproducibility(
    sampler: LengthAwareBatchSampler,
) -> None:
    """Reconstruct a previous epoch's sample ordering."""
    sampler.set_epoch(3)

    original_batches = list(sampler)

    sampler.set_epoch(4)

    list(sampler)

    sampler.set_epoch(3)

    assert list(sampler) == original_batches


def test_epoch_sample_conservation(
    sampler: LengthAwareBatchSampler,
    sequence_lengths: list[int],
) -> None:
    """Preserve all sample identifiers across multiple epochs."""
    for epoch in range(5):
        sampler.set_epoch(epoch)

        indices = [
            index
            for batch in sampler
            for index in batch
        ]

        assert sorted(indices) == list(
            range(len(sequence_lengths))
        )


def test_global_random_state_is_preserved(
    sampler: LengthAwareBatchSampler,
) -> None:
    """Avoid changing Python's global random generator."""
    initial_state = random.getstate()

    list(sampler)

    assert random.getstate() == initial_state


def test_padding_reduction() -> None:
    """Reduce padding compared with conventional random batching."""
    sequence_lengths = [
        10 + index * 10
        for index in range(100)
    ]

    batch_size = 5

    indices = list(
        range(len(sequence_lengths))
    )

    random.Random(42).shuffle(indices)

    random_batches = [
        indices[start:start + batch_size]
        for start in range(
            0,
            len(indices),
            batch_size,
        )
    ]

    length_aware_batches = list(
        LengthAwareBatchSampler(
            sequence_lengths,
            batch_size=batch_size,
            bucket_size_multiplier=100,
            random_seed=42,
        )
    )

    def allocated_positions(
        batches: list[list[int]],
    ) -> int:
        """Calculate total allocated sequence positions."""
        return sum(
            len(batch) * max(
                sequence_lengths[index]
                for index in batch
            )
            for batch in batches
        )

    assert (
        allocated_positions(length_aware_batches)
        < allocated_positions(random_batches)
    )


def test_single_sample() -> None:
    """Support a dataset containing a single sample."""
    sampler = LengthAwareBatchSampler(
        [25],
        batch_size=8,
    )

    assert list(sampler) == [[0]]
    assert len(sampler) == 1


def test_batch_size_one(
    sequence_lengths: list[int],
) -> None:
    """Support batches containing exactly one sample."""
    sampler = LengthAwareBatchSampler(
        sequence_lengths,
        batch_size=1,
    )

    batches = list(sampler)

    assert len(batches) == len(sequence_lengths)

    assert all(
        len(batch) == 1
        for batch in batches
    )


def test_reject_empty_sequence_lengths() -> None:
    """Reject an empty sequence-length collection."""
    with pytest.raises(
        ValueError,
        match="must not be empty",
    ):
        LengthAwareBatchSampler(
            [],
            batch_size=8,
        )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_reject_invalid_batch_size(
    batch_size: int,
) -> None:
    """Reject nonpositive batch sizes."""
    with pytest.raises(
        ValueError,
        match="Batch size must be positive",
    ):
        LengthAwareBatchSampler(
            [10, 20],
            batch_size=batch_size,
        )


@pytest.mark.parametrize("multiplier", [0, -1])
def test_reject_invalid_bucket_multiplier(
    multiplier: int,
) -> None:
    """Reject nonpositive bucket size multipliers."""
    with pytest.raises(
        ValueError,
        match="Bucket size multiplier must be positive",
    ):
        LengthAwareBatchSampler(
            [10, 20],
            batch_size=8,
            bucket_size_multiplier=multiplier,
        )


@pytest.mark.parametrize(
    "sequence_lengths",
    [[10, 0], [10, -5]],
)
def test_reject_nonpositive_sequence_lengths(
    sequence_lengths: list[int],
) -> None:
    """Reject invalid trajectory sequence lengths."""
    with pytest.raises(
        ValueError,
        match="Sequence lengths must be positive",
    ):
        LengthAwareBatchSampler(
            sequence_lengths,
            batch_size=8,
        )


def test_reject_negative_epoch(
    sampler: LengthAwareBatchSampler,
) -> None:
    """Reject negative epoch identifiers."""
    with pytest.raises(
        ValueError,
        match="Epoch must be nonnegative",
    ):
        sampler.set_epoch(-1)
