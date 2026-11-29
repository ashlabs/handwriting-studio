
"""Tests for reproducible handwriting DataLoader construction.

Temporary numerical caches and configuration artifacts are used
to validate pipeline behavior independently of the BRUSH dataset.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from handwriting_studio.batch_collation import (
    HandwritingBatch,
)
from handwriting_studio.data_pipeline import (
    DataLoaderConfiguration,
    create_data_loader,
)
from handwriting_studio.handwriting_dataset import (
    calculate_file_fingerprint,
)


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    """Construct a controlled project artifact structure."""
    configuration_directory = tmp_path / "configs"

    cache_directory = (
        tmp_path / "data/processed/model_ready"
    )

    report_directory = (
        tmp_path / "reports/training_data_preparation"
    )

    for directory in (
        configuration_directory,
        cache_directory,
        report_directory,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    tokenizer_path = (
        configuration_directory / "tokenizer.json"
    )

    normalization_path = (
        configuration_directory / "normalization.json"
    )

    tokenizer_path.write_text(
        json.dumps({"vocabulary_size": 8}),
        encoding="utf-8",
    )

    normalization_path.write_text(
        json.dumps({"shared_scale": 1.0}),
        encoding="utf-8",
    )

    number_of_records = 12

    text_sequences = []
    trajectory_sequences = []

    text_offsets = [0]
    trajectory_offsets = [0]

    for sample_index in range(number_of_records):
        text_tokens = np.array(
            [1, 3, 4, 2],
            dtype=np.int64,
        )

        trajectory_length = sample_index + 2

        trajectory = np.zeros(
            (trajectory_length, 4),
            dtype=np.float32,
        )

        trajectory[1:, 0] = 1.0
        trajectory[-1, 2:] = 1.0

        text_sequences.append(text_tokens)
        trajectory_sequences.append(trajectory)

        text_offsets.append(
            text_offsets[-1] + len(text_tokens)
        )

        trajectory_offsets.append(
            trajectory_offsets[-1]
            + trajectory_length
        )

    partition_statistics = {}

    for partition in (
        "training",
        "validation",
        "testing",
    ):
        cache_path = (
            cache_directory / f"{partition}.npz"
        )

        np.savez(
            cache_path,
            text_tokens=np.concatenate(
                text_sequences
            ),
            text_offsets=np.asarray(
                text_offsets,
                dtype=np.int64,
            ),
            trajectory_features=np.concatenate(
                trajectory_sequences,
                axis=0,
            ),
            trajectory_offsets=np.asarray(
                trajectory_offsets,
                dtype=np.int64,
            ),
        )

        partition_statistics[partition] = {
            "records": number_of_records,
            "cache_sha256": (
                calculate_file_fingerprint(
                    cache_path
                )
            ),
        }

    report = {
        "vocabulary_size": 8,
        "tokenizer_configuration_sha256": (
            calculate_file_fingerprint(
                tokenizer_path
            )
        ),
        "normalization_configuration_sha256": (
            calculate_file_fingerprint(
                normalization_path
            )
        ),
        "partitions": partition_statistics,
    }

    report_path = (
        report_directory / "summary.json"
    )

    report_path.write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    return tmp_path


@pytest.mark.parametrize(
    "partition",
    ["training", "validation", "testing"],
)
def test_create_partition_loader(
    project_root: Path,
    partition: str,
) -> None:
    """Construct a valid DataLoader for each partition."""
    pipeline = create_data_loader(
        partition=partition,
        project_root=project_root,
    )

    assert pipeline.partition == partition
    assert len(pipeline.dataset) == 12
    assert len(pipeline.data_loader) == 2


def test_default_configuration() -> None:
    """Preserve the initial data loading configuration."""
    configuration = DataLoaderConfiguration()

    assert configuration.batch_size == 8
    assert configuration.bucket_size_multiplier == 100
    assert configuration.random_seed == 42
    assert configuration.num_workers == 0


def test_custom_batch_size(
    project_root: Path,
) -> None:
    """Apply a custom batch size during loader construction."""
    pipeline = create_data_loader(
        partition="training",
        project_root=project_root,
        configuration=DataLoaderConfiguration(
            batch_size=3,
        ),
    )

    assert len(pipeline.data_loader) == 4

    for batch in pipeline.data_loader:
        assert batch.batch_size == 3


def test_complete_epoch_coverage(
    project_root: Path,
) -> None:
    """Consume every sample exactly once during an epoch."""
    pipeline = create_data_loader(
        partition="training",
        project_root=project_root,
    )

    sample_indices = []

    for batch in pipeline.data_loader:
        sample_indices.extend(
            batch.sample_indices.tolist()
        )

    assert sorted(sample_indices) == list(range(12))


def test_structured_batch_output(
    project_root: Path,
) -> None:
    """Return the expected autoregressive batch representation."""
    pipeline = create_data_loader(
        partition="training",
        project_root=project_root,
    )

    batch = next(iter(pipeline.data_loader))

    assert isinstance(batch, HandwritingBatch)
    assert batch.decoder_inputs.shape[-1] == 5
    assert batch.trajectory_targets.shape[-1] == 4


def test_training_epoch_reproducibility(
    project_root: Path,
) -> None:
    """Change training order across epochs and restore prior order."""
    pipeline = create_data_loader(
        partition="training",
        project_root=project_root,
    )

    pipeline.set_epoch(0)
    first_order = list(pipeline.batch_sampler)

    pipeline.set_epoch(1)
    second_order = list(pipeline.batch_sampler)

    assert first_order != second_order

    pipeline.set_epoch(0)

    assert list(
        pipeline.batch_sampler
    ) == first_order


@pytest.mark.parametrize(
    "partition",
    ["validation", "testing"],
)
def test_evaluation_order_is_fixed(
    project_root: Path,
    partition: str,
) -> None:
    """Preserve evaluation ordering across epoch changes."""
    pipeline = create_data_loader(
        partition=partition,
        project_root=project_root,
    )

    first_order = list(pipeline.batch_sampler)

    pipeline.set_epoch(5)

    assert list(
        pipeline.batch_sampler
    ) == first_order


def test_reject_unsupported_partition(
    project_root: Path,
) -> None:
    """Reject unknown dataset partition names."""
    with pytest.raises(
        ValueError,
        match="Unsupported dataset partition",
    ):
        create_data_loader(
            partition="unknown",
            project_root=project_root,
        )


def test_reject_negative_worker_count(
    project_root: Path,
) -> None:
    """Reject invalid worker configuration."""
    with pytest.raises(
        ValueError,
        match="Number of workers must be nonnegative",
    ):
        create_data_loader(
            partition="training",
            project_root=project_root,
            configuration=DataLoaderConfiguration(
                num_workers=-1,
            ),
        )


def test_reject_negative_epoch(
    project_root: Path,
) -> None:
    """Reject invalid epoch identifiers."""
    pipeline = create_data_loader(
        partition="training",
        project_root=project_root,
    )

    with pytest.raises(
        ValueError,
        match="Epoch must be nonnegative",
    ):
        pipeline.set_epoch(-1)


@pytest.mark.parametrize(
    "artifact",
    ["tokenizer", "normalization"],
)
def test_reject_modified_configuration(
    project_root: Path,
    artifact: str,
) -> None:
    """Reject configurations inconsistent with cached representations."""
    configuration_path = (
        project_root / "configs" / f"{artifact}.json"
    )

    configuration_path.write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="configuration fingerprint mismatch",
    ):
        create_data_loader(
            partition="training",
            project_root=project_root,
        )


def test_reject_modified_cache(
    project_root: Path,
) -> None:
    """Reject unexpected changes to a dataset cache."""
    cache_path = (
        project_root
        / "data/processed/model_ready/training.npz"
    )

    with cache_path.open("ab") as cache_file:
        cache_file.write(b"modified")

    with pytest.raises(
        ValueError,
        match="Dataset cache fingerprint mismatch",
    ):
        create_data_loader(
            partition="training",
            project_root=project_root,
        )


def test_reject_missing_cache(
    project_root: Path,
) -> None:
    """Reject a missing partition cache."""
    cache_path = (
        project_root
        / "data/processed/model_ready/training.npz"
    )

    cache_path.unlink()

    with pytest.raises(FileNotFoundError):
        create_data_loader(
            partition="training",
            project_root=project_root,
        )
