
"""Construct reproducible handwriting DataLoaders.

The data pipeline combines validated numerical caches, length-aware
batch sampling, and autoregressive batch collation.

Frozen configuration fingerprints are verified before constructing
a DataLoader. No preprocessing parameters are fitted or modified.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from torch.utils.data import DataLoader

from handwriting_studio.batch_collation import (
    collate_handwriting_samples,
)
from handwriting_studio.handwriting_dataset import (
    HandwritingDataset,
    calculate_file_fingerprint,
)
from handwriting_studio.length_aware_batch_sampler import (
    LengthAwareBatchSampler,
)


PartitionName = Literal[
    "training",
    "validation",
    "testing",
]


@dataclass(frozen=True)
class DataLoaderConfiguration:
    """Configuration for length-aware handwriting batching."""

    batch_size: int = 8
    bucket_size_multiplier: int = 100
    random_seed: int = 42
    num_workers: int = 0


@dataclass(frozen=True)
class HandwritingDataLoader:
    """DataLoader and associated epoch-aware sampling interface.

    Attributes:
        partition: Dataset partition name.
        dataset: Validated handwriting dataset.
        batch_sampler: Length-aware batch sampler.
        data_loader: PyTorch DataLoader.
    """

    partition: PartitionName
    dataset: HandwritingDataset
    batch_sampler: LengthAwareBatchSampler
    data_loader: DataLoader

    def set_epoch(self, epoch: int) -> None:
        """Update training ordering while preserving evaluation order."""
        if epoch < 0:
            raise ValueError(
                "Epoch must be nonnegative"
            )

        if self.partition == "training":
            self.batch_sampler.set_epoch(epoch)
        else:
            self.batch_sampler.set_epoch(0)


def create_data_loader(
    partition: PartitionName,
    project_root: Path = Path("."),
    configuration: DataLoaderConfiguration = (
        DataLoaderConfiguration()
    ),
) -> HandwritingDataLoader:
    """Construct a DataLoader for a frozen dataset partition.

    Args:
        partition: Training, validation, or testing partition.
        project_root: Root directory containing project artifacts.
        configuration: Batch sampling and loading configuration.

    Returns:
        DataLoader with its dataset and associated batch sampler.

    Raises:
        ValueError: If the partition, configuration, or artifact
            fingerprints are invalid.
    """
    if partition not in {
        "training",
        "validation",
        "testing",
    }:
        raise ValueError(
            f"Unsupported dataset partition: {partition}"
        )

    if configuration.num_workers < 0:
        raise ValueError(
            "Number of workers must be nonnegative"
        )

    project_root = Path(project_root)

    report_path = (
        project_root
        / "reports"
        / "training_data_preparation"
        / "summary.json"
    )

    with report_path.open(
        encoding="utf-8"
    ) as report_file:
        report = json.load(report_file)

    configuration_artifacts = {
        "tokenizer": (
            project_root
            / "configs"
            / "tokenizer.json"
        ),
        "normalization": (
            project_root
            / "configs"
            / "normalization.json"
        ),
    }

    # Ensure that cached representations correspond to the
    # frozen tokenizer and normalization configurations.
    for artifact_name, artifact_path in (
        configuration_artifacts.items()
    ):
        expected_fingerprint = report[
            f"{artifact_name}_configuration_sha256"
        ]

        actual_fingerprint = (
            calculate_file_fingerprint(artifact_path)
        )

        if actual_fingerprint != expected_fingerprint:
            raise ValueError(
                f"{artifact_name} configuration "
                "fingerprint mismatch"
            )

    partition_statistics = report[
        "partitions"
    ][partition]

    cache_path = (
        project_root
        / "data"
        / "processed"
        / "model_ready"
        / f"{partition}.npz"
    )

    dataset = HandwritingDataset(
        cache_path=cache_path,
        vocabulary_size=report["vocabulary_size"],
        expected_fingerprint=(
            partition_statistics["cache_sha256"]
        ),
        expected_record_count=(
            partition_statistics["records"]
        ),
    )

    batch_sampler = LengthAwareBatchSampler(
        sequence_lengths=(
            dataset.trajectory_lengths.tolist()
        ),
        batch_size=configuration.batch_size,
        bucket_size_multiplier=(
            configuration.bucket_size_multiplier
        ),
        random_seed=configuration.random_seed,
        drop_last=False,
    )

    data_loader = DataLoader(
        dataset=dataset,
        batch_sampler=batch_sampler,
        num_workers=configuration.num_workers,
        collate_fn=collate_handwriting_samples,
    )

    return HandwritingDataLoader(
        partition=partition,
        dataset=dataset,
        batch_sampler=batch_sampler,
        data_loader=data_loader,
    )
