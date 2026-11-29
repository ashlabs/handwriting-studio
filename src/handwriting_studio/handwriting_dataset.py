
"""PyTorch dataset for paired text and handwriting sequences.

Packed numerical arrays are loaded from validated local NumPy caches.
Individual variable-length samples are retrieved using sequence offsets.

Padding and autoregressive decoder input construction are handled
separately during batch collation.
"""

import hashlib
import operator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset


@dataclass(frozen=True)
class HandwritingSample:
    """Individual text-conditioned handwriting sample.

    Attributes:
        sample_index: Position within the frozen partition manifest.
        text_tokens: Int64 tensor of shape (text_length,).
        trajectory_features: Float32 tensor of shape
            (trajectory_length, 4).
    """

    sample_index: int
    text_tokens: torch.Tensor
    trajectory_features: torch.Tensor


def calculate_file_fingerprint(
    file_path: Path,
) -> str:
    """Calculate a file's SHA-256 fingerprint incrementally."""
    fingerprint = hashlib.sha256()

    with file_path.open("rb") as input_file:
        for block in iter(
            lambda: input_file.read(1024 * 1024),
            b"",
        ):
            fingerprint.update(block)

    return fingerprint.hexdigest()


def validate_offsets(
    offsets: NDArray[np.int64],
    packed_array_length: int,
    sequence_name: str,
) -> None:
    """Validate boundaries for packed variable-length sequences.

    Each sequence must contain at least one element. Offsets
    must begin at zero, increase strictly, and terminate at
    the total length of the corresponding packed array.
    """
    if (
        offsets.ndim != 1
        or offsets.dtype != np.int64
        or len(offsets) < 2
    ):
        raise ValueError(
            f"Invalid {sequence_name} offset array"
        )

    if offsets[0] != 0:
        raise ValueError(
            f"{sequence_name} offsets must begin at zero"
        )

    if offsets[-1] != packed_array_length:
        raise ValueError(
            f"{sequence_name} offsets must match packed array length"
        )

    if not np.all(offsets[1:] > offsets[:-1]):
        raise ValueError(
            f"{sequence_name} offsets must increase strictly"
        )


class HandwritingDataset(Dataset[HandwritingSample]):
    """In-memory dataset backed by validated packed NumPy arrays."""

    REQUIRED_ARRAYS = frozenset({
        "text_tokens",
        "text_offsets",
        "trajectory_features",
        "trajectory_offsets",
    })

    def __init__(
        self,
        cache_path: Path,
        vocabulary_size: int,
        expected_fingerprint: str | None = None,
        expected_record_count: int | None = None,
    ) -> None:
        """Load and validate a model-ready dataset partition.

        Args:
            cache_path: Path to the partition's NumPy cache.
            vocabulary_size: Number of supported tokenizer tokens.
            expected_fingerprint: Optional frozen SHA-256 cache hash.
            expected_record_count: Optional expected sample count.

        Raises:
            FileNotFoundError: If the cache does not exist.
            ValueError: If the cache fails structural or numerical
                validation.
        """
        cache_path = Path(cache_path)

        if vocabulary_size <= 3:
            raise ValueError(
                "Vocabulary must contain character tokens"
            )

        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Dataset cache not found: {cache_path}"
            )

        if expected_fingerprint is not None:
            actual_fingerprint = (
                calculate_file_fingerprint(cache_path)
            )

            if actual_fingerprint != expected_fingerprint:
                raise ValueError(
                    "Dataset cache fingerprint mismatch"
                )

        with np.load(
            cache_path,
            allow_pickle=False,
        ) as cached_arrays:
            if (
                set(cached_arrays.files)
                != self.REQUIRED_ARRAYS
            ):
                raise ValueError(
                    "Unexpected dataset cache arrays"
                )

            self._text_tokens = (
                cached_arrays["text_tokens"]
            )

            self._text_offsets = (
                cached_arrays["text_offsets"]
            )

            self._trajectory_features = (
                cached_arrays["trajectory_features"]
            )

            self._trajectory_offsets = (
                cached_arrays["trajectory_offsets"]
            )

        self._validate_arrays(vocabulary_size)

        self._number_of_records = (
            len(self._text_offsets) - 1
        )

        if (
            expected_record_count is not None
            and self._number_of_records
            != expected_record_count
        ):
            raise ValueError(
                "Dataset record count mismatch"
            )

    def _validate_arrays(
        self,
        vocabulary_size: int,
    ) -> None:
        """Validate cached array dimensions, types, and boundaries."""
        if (
            self._text_tokens.ndim != 1
            or self._text_tokens.dtype != np.int64
        ):
            raise ValueError(
                "Text tokens must be a one-dimensional Int64 array"
            )

        if (
            self._trajectory_features.ndim != 2
            or self._trajectory_features.shape[1] != 4
            or self._trajectory_features.dtype != np.float32
        ):
            raise ValueError(
                "Trajectory features must be a Float32 array "
                "with shape (number_of_points, 4)"
            )

        if not np.isfinite(
            self._trajectory_features
        ).all():
            raise ValueError(
                "Trajectory features contain nonfinite values"
            )

        if (
            np.any(self._text_tokens < 0)
            or np.any(
                self._text_tokens >= vocabulary_size
            )
        ):
            raise ValueError(
                "Dataset contains invalid token identifiers"
            )

        validate_offsets(
            self._text_offsets,
            len(self._text_tokens),
            "Text",
        )

        validate_offsets(
            self._trajectory_offsets,
            len(self._trajectory_features),
            "Trajectory",
        )

        if (
            len(self._text_offsets)
            != len(self._trajectory_offsets)
        ):
            raise ValueError(
                "Text and trajectory sample counts differ"
            )

    @property
    def text_lengths(self) -> NDArray[np.int64]:
        """Return text sequence lengths for all samples."""
        return np.diff(self._text_offsets)

    @property
    def trajectory_lengths(self) -> NDArray[np.int64]:
        """Return trajectory lengths for length-aware batching."""
        return np.diff(self._trajectory_offsets)

    def __len__(self) -> int:
        """Return the number of handwriting samples."""
        return self._number_of_records

    def __getitem__(
        self,
        index: int,
    ) -> HandwritingSample:
        """Retrieve an individual unpadded handwriting sample.

        Negative indexing follows standard Python sequence behavior.

        Returned tensors contain independent copies to prevent
        downstream operations from modifying the dataset cache.
        """
        if isinstance(index, bool):
            raise TypeError(
                "Dataset index must be an integer"
            )

        index = operator.index(index)

        if index < 0:
            index += len(self)

        if index < 0 or index >= len(self):
            raise IndexError(
                "Handwriting dataset index out of range"
            )

        text_start = int(self._text_offsets[index])
        text_end = int(self._text_offsets[index + 1])

        trajectory_start = int(
            self._trajectory_offsets[index]
        )

        trajectory_end = int(
            self._trajectory_offsets[index + 1]
        )

        text_tokens = torch.from_numpy(
            self._text_tokens[
                text_start:text_end
            ].copy()
        )

        trajectory_features = torch.from_numpy(
            self._trajectory_features[
                trajectory_start:trajectory_end
            ].copy()
        )

        return HandwritingSample(
            sample_index=index,
            text_tokens=text_tokens,
            trajectory_features=trajectory_features,
        )
