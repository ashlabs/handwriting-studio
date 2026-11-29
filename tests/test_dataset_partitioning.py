
"""Tests for reproducible, writer-disjoint dataset partitioning.

Controlled metadata records are used to verify partition allocation,
record conservation, text classification, and leakage prevention.

These records are test fixtures and are not used for model training.
"""

from collections import Counter
from dataclasses import replace
import random

import pytest

from handwriting_studio.dataset_partitioning import (
    DatasetPartitions,
    RecordMetadata,
    create_dataset_partitions,
    get_character_coverage,
    get_text_prompts,
    get_writer_ids,
    summarize_partition,
    validate_dataset_partitions
)


@pytest.fixture
def eligible_records() -> list[RecordMetadata]:
    """Create metadata for ten writers with shared and unique text."""
    records: list[RecordMetadata] = []

    for writer_id in range(10):
        text_prompts = [
            "abc",
            f"abc{writer_id}"
        ]

        for sample_id, text in enumerate(text_prompts):
            original_record_name = (
                f"BRUSH/{writer_id}/{sample_id}"
            )

            records.append({
                "writer_id": writer_id,
                "sample_id": sample_id,
                "original_record_name": original_record_name,
                "record_name": (
                    f"{original_record_name}_resample20"
                ),
                "text": text,
                "number_of_points": 20,
                "number_of_characters": len(text),
                "number_of_strokes": 3,
                "trajectory_sha256": (
                    f"fixture-{writer_id}-{sample_id}"
                )
            })

    return records


@pytest.fixture
def dataset_partitions(
    eligible_records: list[RecordMetadata]
) -> DatasetPartitions:
    """Provide reproducible partitions for controlled test records."""
    return create_dataset_partitions(
        eligible_records,
        random_seed=42,
        training_fraction=0.6,
        validation_fraction=0.2
    )


def test_writer_allocation(
    dataset_partitions: DatasetPartitions
) -> None:
    """Allocate writers according to the specified fractions."""
    assert len(get_writer_ids(dataset_partitions.training)) == 6

    assert len(get_writer_ids(dataset_partitions.validation)) == 2

    assert len(get_writer_ids(dataset_partitions.testing)) == 2


def test_writer_isolation(
    dataset_partitions: DatasetPartitions
) -> None:
    """Ensure writers never appear across multiple partitions."""
    training_writers = get_writer_ids(dataset_partitions.training)

    validation_writers = get_writer_ids(dataset_partitions.validation)

    testing_writers = get_writer_ids(dataset_partitions.testing)

    assert training_writers.isdisjoint(validation_writers)
    assert training_writers.isdisjoint(testing_writers)
    assert validation_writers.isdisjoint(testing_writers)


def test_record_conservation(
    dataset_partitions: DatasetPartitions,
    eligible_records: list[RecordMetadata]
) -> None:
    """Ensure every eligible record is assigned exactly once."""
    assigned_records = (
        dataset_partitions.training
        + dataset_partitions.validation
        + dataset_partitions.testing
    )

    assert len(assigned_records) == len(eligible_records)

    assert Counter(
        record["record_name"]
        for record in assigned_records
    ) == Counter(
        record["record_name"]
        for record in eligible_records
    )


def test_partition_reproducibility(
    eligible_records: list[RecordMetadata]
) -> None:
    """Produce identical partitions when the seed is unchanged."""
    first_result = create_dataset_partitions(
        eligible_records,
        random_seed=42
    )

    second_result = create_dataset_partitions(
        eligible_records,
        random_seed=42
    )

    assert first_result == second_result


def test_manifest_order_independence(
    eligible_records: list[RecordMetadata]
) -> None:
    """Produce identical partitions regardless of manifest ordering."""
    original_result = create_dataset_partitions(
        eligible_records,
        random_seed=42
    )

    reversed_result = create_dataset_partitions(
        list(reversed(eligible_records)),
        random_seed=42
    )

    assert original_result == reversed_result


def test_global_random_state_is_preserved(
    eligible_records: list[RecordMetadata]
) -> None:
    """Avoid modifying the application's global random state."""
    initial_random_state = random.getstate()

    create_dataset_partitions(
        eligible_records,
        random_seed=42
    )

    assert random.getstate() == initial_random_state


def test_familiar_text_classification(
    dataset_partitions: DatasetPartitions
) -> None:
    """Classify test records containing training text correctly."""
    familiar_records = (dataset_partitions.familiar_text_testing)

    training_texts = get_text_prompts(dataset_partitions.training)

    assert len(familiar_records) == 2

    assert all(
        record["text"] in training_texts
        for record in familiar_records
    )


def test_unseen_text_classification(
    dataset_partitions: DatasetPartitions
) -> None:
    """Exclude training and validation prompts from unseen testing."""
    unseen_records = dataset_partitions.unseen_text_testing

    development_texts = (
        get_text_prompts(dataset_partitions.training)
        | get_text_prompts(dataset_partitions.validation)
    )

    assert len(unseen_records) == 2

    assert get_text_prompts(
        unseen_records
    ).isdisjoint(development_texts)


def test_validation_only_text_classification(
    eligible_records: list[RecordMetadata],
    dataset_partitions: DatasetPartitions
) -> None:
    """Classify text appearing in validation but not training."""
    validation_writers = get_writer_ids(dataset_partitions.validation)

    testing_writers = get_writer_ids(dataset_partitions.testing)

    selected_writers = {min(validation_writers), min(testing_writers)}

    modified_records = [
        record.copy()
        for record in eligible_records
    ]

    shared_text = "validation only"

    for record in modified_records:
        if (
            record["writer_id"] in selected_writers
            and record["sample_id"] == 1
        ):
            record["text"] = shared_text
            record["number_of_characters"] = len(shared_text)

    result = create_dataset_partitions(
        modified_records,
        random_seed=42,
        training_fraction=0.6,
        validation_fraction=0.2,
    )

    assert len(result.validation_only_text_testing) == 1

    assert (
        result.validation_only_text_testing[0]["text"]
        == shared_text
    )

    assert shared_text not in get_text_prompts(
        result.training
    )


def test_complete_test_classification(
    dataset_partitions: DatasetPartitions,
) -> None:
    """Assign every test record to exactly one text subset."""
    classified_records = (
        dataset_partitions.familiar_text_testing
        + dataset_partitions.validation_only_text_testing
        + dataset_partitions.unseen_text_testing
    )

    assert Counter(
        record["record_name"]
        for record in classified_records
    ) == Counter(
        record["record_name"]
        for record in dataset_partitions.testing
    )


def test_character_coverage() -> None:
    """Calculate character frequencies from target text."""
    records = (
        {"text": "aba"},
        {"text": "bc"}
    )

    assert get_character_coverage(records) == {
        "a": 2,
        "b": 2,
        "c": 1
    }


def test_partition_summary(
    dataset_partitions: DatasetPartitions
) -> None:
    """Report accurate aggregate partition statistics."""
    summary = summarize_partition(dataset_partitions.training)

    assert summary == {
        "records": 12,
        "writers": 6,
        "distinct_texts": 7,
        "distinct_characters": 9
    }


def test_reject_empty_records() -> None:
    """Reject partitioning without eligible records."""
    with pytest.raises(
        ValueError,
        match="No eligible records"
    ):
        create_dataset_partitions([])


@pytest.mark.parametrize(
    ("training_fraction", "validation_fraction"),
    [
        (0.0, 0.1),
        (1.0, 0.1),
        (0.8, 0.0),
        (0.8, -0.1),
        (0.8, 0.2),
        (0.8, 0.4)
    ]
)
def test_reject_invalid_fractions(
    eligible_records: list[RecordMetadata],
    training_fraction: float,
    validation_fraction: float
) -> None:
    """Reject invalid or incompatible partition fractions."""
    with pytest.raises(
        ValueError,
        match="Invalid partition fractions"
    ):
        create_dataset_partitions(
            eligible_records,
            training_fraction=training_fraction,
            validation_fraction=validation_fraction
        )


def test_reject_insufficient_writers(
    eligible_records: list[RecordMetadata]
) -> None:
    """Reject allocations that leave an empty writer partition."""
    single_writer_records = [
        record
        for record in eligible_records
        if record["writer_id"] == 0
    ]

    with pytest.raises(
        ValueError,
        match="at least one writer"
    ):
        create_dataset_partitions(single_writer_records)


def test_reject_duplicate_record_names(
    eligible_records: list[RecordMetadata]
) -> None:
    """Reject duplicate record identifiers."""
    duplicate_records = (
        eligible_records + [eligible_records[0].copy()]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate record names"
    ):
        create_dataset_partitions(duplicate_records)


def test_reject_duplicate_trajectories(
    eligible_records: list[RecordMetadata]
) -> None:
    """Reject duplicate trajectory hashes."""
    modified_records = [
        record.copy()
        for record in eligible_records
    ]

    modified_records[1]["trajectory_sha256"] = (
        modified_records[0]["trajectory_sha256"]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate trajectories"
    ):
        create_dataset_partitions(modified_records)


def test_partition_validation(
    dataset_partitions: DatasetPartitions,
    eligible_records: list[RecordMetadata]
) -> None:
    """Verify partition isolation and detect incomplete coverage."""
    acceptance_checks = validate_dataset_partitions(
        dataset_partitions,
        eligible_records
    )

    # Unique writer digits deliberately cause incomplete training
    # character coverage in this controlled fixture.
    assert not acceptance_checks["complete_training_character_coverage"]

    for check_name, passed in acceptance_checks.items():
        if check_name != "complete_training_character_coverage":
            assert passed, check_name


def test_detect_writer_leakage(
    dataset_partitions: DatasetPartitions,
    eligible_records: list[RecordMetadata]
) -> None:
    """Detect a training writer incorrectly included in testing."""
    modified_partitions = replace(
        dataset_partitions,
        testing=(
            dataset_partitions.testing
            + (dataset_partitions.training[0],)
        )
    )

    acceptance_checks = validate_dataset_partitions(
        modified_partitions,
        eligible_records
    )

    assert not acceptance_checks["no_writer_overlap"]
    assert not acceptance_checks["no_record_overlap"]
    assert not acceptance_checks["no_trajectory_overlap"]
    assert not acceptance_checks["all_records_preserved"]
