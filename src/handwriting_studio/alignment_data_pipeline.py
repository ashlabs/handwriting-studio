
"""Load and batch handwriting samples with character alignment targets."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from handwriting_studio.batch_collation import (
    HandwritingBatch,
    collate_handwriting_samples,
)
from handwriting_studio.handwriting_dataset import (
    HandwritingDataset,
    HandwritingSample,
    calculate_file_fingerprint,
    validate_offsets,
)
from handwriting_studio.length_aware_batch_sampler import (
    LengthAwareBatchSampler,
)


AlignmentPartition = Literal["training", "validation"]


@dataclass(frozen=True)
class AlignedHandwritingSample:
    """Handwriting sample with point-level character supervision.

    Character positions identify encoder token positions, including
    the offset introduced by the BOS token.

    Character completion targets indicate the final trajectory point
    associated with each drawable character.
    """

    sample: HandwritingSample
    character_positions: torch.Tensor
    character_completion_targets: torch.Tensor


class AlignedHandwritingDataset(
    Dataset[AlignedHandwritingSample]
):
    """Combine baseline samples with companion alignment targets."""

    def __init__(
        self,
        partition: AlignmentPartition,
        project_root: Path = Path("."),
    ) -> None:
        """Load a verified baseline dataset and its alignment cache."""
        if partition not in ("training", "validation"):
            raise ValueError(
                "Unsupported alignment partition"
            )

        baseline_report_path = (
            project_root
            / "reports/training_data_preparation/summary.json"
        )

        alignment_report_path = (
            project_root
            / "reports/alignment_data_preparation/summary.json"
        )

        baseline_report = json.loads(
            baseline_report_path.read_text(
                encoding="utf-8"
            )
        )

        alignment_report = json.loads(
            alignment_report_path.read_text(
                encoding="utf-8"
            )
        )

        if calculate_file_fingerprint(
            baseline_report_path
        ) != alignment_report["baseline_report_sha256"]:
            raise ValueError(
                "Baseline report fingerprint mismatch"
            )

        baseline_metadata = baseline_report[
            "partitions"
        ][partition]

        alignment_metadata = alignment_report[
            "partitions"
        ][partition]

        if (
            baseline_metadata["cache_sha256"]
            != alignment_metadata["baseline_cache_sha256"]
        ):
            raise ValueError(
                "Incompatible baseline and alignment caches"
            )

        self._baseline_dataset = HandwritingDataset(
            cache_path=(
                project_root
                / "data/processed/model_ready"
                / f"{partition}.npz"
            ),
            vocabulary_size=baseline_report[
                "vocabulary_size"
            ],
            expected_fingerprint=baseline_metadata[
                "cache_sha256"
            ],
            expected_record_count=baseline_metadata[
                "records"
            ],
        )

        alignment_cache_path = (
            project_root
            / "data/processed/alignment_ready"
            / f"{partition}.npz"
        )

        if calculate_file_fingerprint(
            alignment_cache_path
        ) != alignment_metadata["cache_sha256"]:
            raise ValueError(
                "Alignment cache fingerprint mismatch"
            )

        with np.load(
            alignment_cache_path,
            allow_pickle=False,
        ) as cache:
            self._sample_indices = cache[
                "sample_indices"
            ]

            self._character_positions = cache[
                "character_positions"
            ]

            self._completion_targets = cache[
                "character_completion_targets"
            ]

            self._trajectory_offsets = cache[
                "trajectory_offsets"
            ]

        self._validate_alignment_arrays(
            alignment_metadata["retained_records"]
        )

    def _validate_alignment_arrays(
        self,
        expected_records: int,
    ) -> None:
        """Validate alignment arrays and baseline sample correspondence."""
        if (
            self._sample_indices.ndim != 1
            or self._sample_indices.dtype != np.int64
            or len(self._sample_indices) != expected_records
        ):
            raise ValueError(
                "Invalid retained sample indices"
            )

        if (
            np.any(self._sample_indices < 0)
            or np.any(
                self._sample_indices
                >= len(self._baseline_dataset)
            )
            or np.any(
                np.diff(self._sample_indices) <= 0
            )
        ):
            raise ValueError(
                "Invalid baseline sample correspondence"
            )

        if (
            self._character_positions.ndim != 1
            or self._character_positions.dtype != np.int64
            or np.any(self._character_positions < 1)
        ):
            raise ValueError(
                "Invalid character positions"
            )

        if (
            self._completion_targets.ndim != 1
            or self._completion_targets.dtype != np.float32
            or not np.isin(
                self._completion_targets,
                [0, 1],
            ).all()
        ):
            raise ValueError(
                "Invalid character completion targets"
            )

        if len(self._character_positions) != len(
            self._completion_targets
        ):
            raise ValueError(
                "Alignment target lengths differ"
            )

        validate_offsets(
            self._trajectory_offsets,
            len(self._character_positions),
            "Alignment",
        )

        if len(self._trajectory_offsets) != (
            expected_records + 1
        ):
            raise ValueError(
                "Alignment record count mismatch"
            )

        expected_lengths = (
            self._baseline_dataset.trajectory_lengths[
                self._sample_indices
            ]
        )

        if not np.array_equal(
            self.trajectory_lengths,
            expected_lengths,
        ):
            raise ValueError(
                "Alignment trajectory lengths differ"
            )

    @property
    def trajectory_lengths(self) -> np.ndarray:
        """Return retained trajectory lengths for batch sampling."""
        return np.diff(self._trajectory_offsets)

    def __len__(self) -> int:
        """Return the number of retained handwriting samples."""
        return len(self._sample_indices)

    def __getitem__(
        self,
        index: int,
    ) -> AlignedHandwritingSample:
        """Retrieve baseline features and corresponding alignment targets."""
        baseline_index = int(
            self._sample_indices[index]
        )

        if index < 0:
            index += len(self)

        start = int(
            self._trajectory_offsets[index]
        )

        end = int(
            self._trajectory_offsets[index + 1]
        )

        return AlignedHandwritingSample(
            sample=self._baseline_dataset[
                baseline_index
            ],
            character_positions=torch.from_numpy(
                self._character_positions[
                    start:end
                ].copy()
            ),
            character_completion_targets=torch.from_numpy(
                self._completion_targets[
                    start:end
                ].copy()
            ),
        )


@dataclass(frozen=True)
class AlignedHandwritingBatch:
    """Baseline batch with padded character alignment supervision.

    Both alignment tensors have shape (B, T), where B is the
    batch size and T is the maximum trajectory length.

    Padded alignment positions use token position zero.
    Padded completion targets are excluded from loss calculations
    using the baseline trajectory padding mask.
    """

    handwriting: HandwritingBatch
    character_positions: torch.Tensor
    character_completion_targets: torch.Tensor

    @property
    def batch_size(self) -> int:
        """Return the number of samples in the batch."""
        return self.handwriting.batch_size

    def to(
        self,
        device: torch.device | str,
        non_blocking: bool = False,
    ) -> "AlignedHandwritingBatch":
        """Transfer trajectory and alignment tensors to the device."""
        return AlignedHandwritingBatch(
            handwriting=self.handwriting.to(
                device,
                non_blocking=non_blocking,
            ),
            character_positions=self.character_positions.to(
                device,
                non_blocking=non_blocking,
            ),
            character_completion_targets=(
                self.character_completion_targets.to(
                    device,
                    non_blocking=non_blocking,
                )
            ),
        )


def collate_aligned_handwriting_samples(
    samples: Sequence[AlignedHandwritingSample],
) -> AlignedHandwritingBatch:
    """Construct a dynamically padded alignment-aware batch."""
    handwriting = collate_handwriting_samples(
        [sample.sample for sample in samples]
    )

    batch_size, maximum_length = (
        handwriting.trajectory_padding_mask.shape
    )

    positions = torch.zeros(
        batch_size,
        maximum_length,
        dtype=torch.int64,
    )

    completions = torch.zeros(
        batch_size,
        maximum_length,
        dtype=torch.float32,
    )

    for batch_index, aligned_sample in enumerate(samples):
        sample = aligned_sample.sample

        length = len(sample.trajectory_features)

        sample_positions = (
            aligned_sample.character_positions
        )

        sample_completions = (
            aligned_sample.character_completion_targets
        )

        if (
            sample_positions.shape != (length,)
            or sample_completions.shape != (length,)
            or sample_positions.dtype != torch.int64
            or sample_completions.dtype != torch.float32
        ):
            raise ValueError(
                "Invalid sample alignment dimensions or types"
            )

        if (
            torch.any(sample_positions < 1)
            or torch.any(
                sample_positions
                >= len(sample.text_tokens) - 1
            )
            or torch.any(
                sample_positions[1:]
                < sample_positions[:-1]
            )
        ):
            raise ValueError(
                "Invalid character progression"
            )

        expected_completions = torch.ones(
            length,
            dtype=torch.float32,
        )

        expected_completions[:-1] = (
            sample_positions[1:]
            != sample_positions[:-1]
        ).float()

        if not torch.equal(
            expected_completions,
            sample_completions,
        ):
            raise ValueError(
                "Character completion targets are inconsistent"
            )

        positions[
            batch_index, :length
        ] = sample_positions

        completions[
            batch_index, :length
        ] = sample_completions

    return AlignedHandwritingBatch(
        handwriting=handwriting,
        character_positions=positions,
        character_completion_targets=completions,
    )


def create_alignment_data_loader(
    partition: AlignmentPartition,
    project_root: Path = Path("."),
    batch_size: int = 8,
    random_seed: int = 42,
) -> DataLoader:
    """Create a length-aware alignment training or validation loader."""
    dataset = AlignedHandwritingDataset(
        partition=partition,
        project_root=project_root,
    )

    batch_sampler = LengthAwareBatchSampler(
        sequence_lengths=dataset.trajectory_lengths.tolist(),
        batch_size=batch_size,
        bucket_size_multiplier=100,
        random_seed=random_seed,
        drop_last=False,
    )

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_aligned_handwriting_samples,
        num_workers=0,
    )
