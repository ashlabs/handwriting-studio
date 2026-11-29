
"""Tests for packed handwriting dataset retrieval and validation."""

from pathlib import Path

import numpy as np
import pytest
import torch

from handwriting_studio.handwriting_dataset import (
    HandwritingDataset,
    calculate_file_fingerprint,
)


@pytest.fixture
def cache_arrays() -> dict[str, np.ndarray]:
    """Provide controlled packed numerical arrays for two samples."""
    return {
        "text_tokens": np.array(
            [1, 3, 4, 2, 1, 5, 2],
            dtype=np.int64,
        ),
        "text_offsets": np.array(
            [0, 4, 7],
            dtype=np.int64,
        ),
        "trajectory_features": np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 2.0, 0.0, 0.0],
                [2.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
                [3.0, 2.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        ),
        "trajectory_offsets": np.array(
            [0, 3, 5],
            dtype=np.int64,
        ),
    }


@pytest.fixture
def cache_path(
    tmp_path: Path,
    cache_arrays: dict[str, np.ndarray],
) -> Path:
    """Create a temporary non-pickle dataset cache."""
    output_path = tmp_path / "dataset.npz"

    np.savez(output_path, **cache_arrays)

    return output_path


@pytest.fixture
def dataset(cache_path: Path) -> HandwritingDataset:
    """Load a controlled handwriting dataset."""
    return HandwritingDataset(
        cache_path=cache_path,
        vocabulary_size=8,
    )


def test_dataset_length(
    dataset: HandwritingDataset,
) -> None:
    """Return the correct number of samples."""
    assert len(dataset) == 2


def test_text_token_retrieval(
    dataset: HandwritingDataset,
) -> None:
    """Retrieve the correct token slice."""
    assert dataset[0].text_tokens.tolist() == [
        1, 3, 4, 2
    ]

    assert dataset[1].text_tokens.tolist() == [
        1, 5, 2
    ]


def test_trajectory_retrieval(
    dataset: HandwritingDataset,
    cache_arrays: dict[str, np.ndarray],
) -> None:
    """Retrieve the correct trajectory slice."""
    np.testing.assert_array_equal(
        dataset[0].trajectory_features.numpy(),
        cache_arrays["trajectory_features"][:3],
    )

    np.testing.assert_array_equal(
        dataset[1].trajectory_features.numpy(),
        cache_arrays["trajectory_features"][3:],
    )


def test_tensor_data_types(
    dataset: HandwritingDataset,
) -> None:
    """Return the required PyTorch tensor types."""
    sample = dataset[0]

    assert sample.text_tokens.dtype == torch.int64

    assert (
        sample.trajectory_features.dtype
        == torch.float32
    )


def test_cpu_tensor_retrieval(
    dataset: HandwritingDataset,
) -> None:
    """Keep sample tensors on the CPU before collation."""
    sample = dataset[0]

    assert sample.text_tokens.device.type == "cpu"

    assert (
        sample.trajectory_features.device.type
        == "cpu"
    )


def test_sample_index(
    dataset: HandwritingDataset,
) -> None:
    """Preserve the sample position within the partition."""
    assert dataset[0].sample_index == 0
    assert dataset[1].sample_index == 1


def test_negative_index(
    dataset: HandwritingDataset,
) -> None:
    """Support standard Python negative indexing."""
    assert dataset[-1].sample_index == 1

    assert torch.equal(
        dataset[-1].text_tokens,
        dataset[1].text_tokens,
    )


@pytest.mark.parametrize("index", [-3, 2, 100])
def test_reject_out_of_range_index(
    dataset: HandwritingDataset,
    index: int,
) -> None:
    """Reject indices outside the dataset boundaries."""
    with pytest.raises(IndexError):
        dataset[index]


@pytest.mark.parametrize("index", [True, 1.5, "0"])
def test_reject_invalid_index_type(
    dataset: HandwritingDataset,
    index: object,
) -> None:
    """Reject unsupported dataset index types."""
    with pytest.raises(TypeError):
        dataset[index]


def test_sequence_lengths(
    dataset: HandwritingDataset,
) -> None:
    """Calculate sequence lengths from packed offsets."""
    assert dataset.text_lengths.tolist() == [4, 3]

    assert dataset.trajectory_lengths.tolist() == [
        3, 2
    ]


def test_cache_mutation_protection(
    dataset: HandwritingDataset,
) -> None:
    """Prevent retrieved tensors from modifying stored samples."""
    sample = dataset[0]

    original_tokens = sample.text_tokens.clone()

    original_features = (
        sample.trajectory_features.clone()
    )

    sample.text_tokens.fill_(0)
    sample.trajectory_features.fill_(0)

    retrieved_sample = dataset[0]

    assert torch.equal(
        retrieved_sample.text_tokens,
        original_tokens,
    )

    assert torch.equal(
        retrieved_sample.trajectory_features,
        original_features,
    )


def test_valid_cache_fingerprint(
    cache_path: Path,
) -> None:
    """Accept a cache matching its expected fingerprint."""
    dataset = HandwritingDataset(
        cache_path=cache_path,
        vocabulary_size=8,
        expected_fingerprint=(
            calculate_file_fingerprint(cache_path)
        ),
    )

    assert len(dataset) == 2


def test_reject_invalid_cache_fingerprint(
    cache_path: Path,
) -> None:
    """Reject unexpectedly modified cache files."""
    with pytest.raises(
        ValueError,
        match="fingerprint mismatch",
    ):
        HandwritingDataset(
            cache_path=cache_path,
            vocabulary_size=8,
            expected_fingerprint="0" * 64,
        )


def test_reject_missing_cache(
    tmp_path: Path,
) -> None:
    """Reject a nonexistent cache file."""
    with pytest.raises(FileNotFoundError):
        HandwritingDataset(
            cache_path=tmp_path / "missing.npz",
            vocabulary_size=8,
        )


def test_reject_invalid_vocabulary(
    cache_path: Path,
) -> None:
    """Reject vocabularies without character tokens."""
    with pytest.raises(
        ValueError,
        match="contain character tokens",
    ):
        HandwritingDataset(
            cache_path=cache_path,
            vocabulary_size=3,
        )


def test_reject_record_count_mismatch(
    cache_path: Path,
) -> None:
    """Reject an unexpected partition sample count."""
    with pytest.raises(
        ValueError,
        match="record count mismatch",
    ):
        HandwritingDataset(
            cache_path=cache_path,
            vocabulary_size=8,
            expected_record_count=3,
        )


def test_reject_missing_cache_array(
    tmp_path: Path,
    cache_arrays: dict[str, np.ndarray],
) -> None:
    """Reject a cache missing a required numerical array."""
    del cache_arrays["text_offsets"]

    output_path = tmp_path / "invalid.npz"

    np.savez(output_path, **cache_arrays)

    with pytest.raises(
        ValueError,
        match="Unexpected dataset cache arrays",
    ):
        HandwritingDataset(output_path, 8)


@pytest.mark.parametrize(
    ("offsets", "expected_message"),
    [
        ([1, 4, 7], "begin at zero"),
        ([0, 4, 6], "match packed array length"),
        ([0, 0, 7], "increase strictly"),
        ([0, 5, 4, 7], "increase strictly"),
    ],
)
def test_reject_invalid_offsets(
    tmp_path: Path,
    cache_arrays: dict[str, np.ndarray],
    offsets: list[int],
    expected_message: str,
) -> None:
    """Reject invalid packed sequence boundaries."""
    cache_arrays["text_offsets"] = np.array(
        offsets,
        dtype=np.int64,
    )

    output_path = tmp_path / "invalid.npz"

    np.savez(output_path, **cache_arrays)

    with pytest.raises(
        ValueError,
        match=expected_message,
    ):
        HandwritingDataset(output_path, 8)


def test_reject_nonfinite_trajectory(
    tmp_path: Path,
    cache_arrays: dict[str, np.ndarray],
) -> None:
    """Reject nonfinite trajectory features."""
    cache_arrays["trajectory_features"][0, 0] = (
        np.nan
    )

    output_path = tmp_path / "invalid.npz"

    np.savez(output_path, **cache_arrays)

    with pytest.raises(
        ValueError,
        match="nonfinite values",
    ):
        HandwritingDataset(output_path, 8)


def test_reject_invalid_token_identifier(
    tmp_path: Path,
    cache_arrays: dict[str, np.ndarray],
) -> None:
    """Reject token identifiers outside the vocabulary."""
    cache_arrays["text_tokens"][1] = 999

    output_path = tmp_path / "invalid.npz"

    np.savez(output_path, **cache_arrays)

    with pytest.raises(
        ValueError,
        match="invalid token identifiers",
    ):
        HandwritingDataset(output_path, 8)


def test_reject_mismatched_sample_counts(
    tmp_path: Path,
    cache_arrays: dict[str, np.ndarray],
) -> None:
    """Reject caches containing unmatched text and trajectories."""
    cache_arrays["trajectory_offsets"] = np.array(
        [0, 5],
        dtype=np.int64,
    )

    output_path = tmp_path / "invalid.npz"

    np.savez(output_path, **cache_arrays)

    with pytest.raises(
        ValueError,
        match="sample counts differ",
    ):
        HandwritingDataset(output_path, 8)
