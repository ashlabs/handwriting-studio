
"""Create reproducible, writer-disjoint handwriting dataset partitions.

All records belonging to a writer are assigned to the same partition.
Test records are classified according to whether their target text
appears in the training or validation partitions.
"""

import random
from collections import Counter
from dataclasses import dataclass
from typing import TypedDict


class RecordMetadata(TypedDict):
    """Metadata associated with an eligible handwriting record."""

    writer_id: int
    sample_id: int
    original_record_name: str
    record_name: str
    text: str
    number_of_points: int
    number_of_characters: int
    number_of_strokes: int
    trajectory_sha256: str


@dataclass(frozen=True)
class DatasetPartitions:
    """Writer-disjoint partitions and classified test subsets."""

    training: tuple[RecordMetadata, ...]
    validation: tuple[RecordMetadata, ...]
    testing: tuple[RecordMetadata, ...]

    familiar_text_testing: tuple[RecordMetadata, ...]
    validation_only_text_testing: tuple[RecordMetadata, ...]
    unseen_text_testing: tuple[RecordMetadata, ...]

    random_seed: int


def get_writer_ids(
    records: tuple[RecordMetadata, ...],
) -> set[int]:
    """Return the distinct writer identifiers in a partition."""
    return {
        record["writer_id"]
        for record in records
    }


def get_text_prompts(
    records: tuple[RecordMetadata, ...]
) -> set[str]:
    """Return the distinct target texts in a partition."""
    return {
        record["text"]
        for record in records
    }


def get_character_coverage(
    records: tuple[RecordMetadata, ...]
) -> Counter[str]:
    """Calculate character frequencies within a partition."""
    character_counts: Counter[str] = Counter()

    for record in records:
        character_counts.update(record["text"])

    return character_counts


def create_dataset_partitions(
    records: list[RecordMetadata],
    random_seed: int = 42,
    training_fraction: float = 0.8,
    validation_fraction: float = 0.1
) -> DatasetPartitions:
    """Create deterministic partitions using writer identifiers.

    Args:
        records: Eligible handwriting record metadata.
        random_seed: Seed controlling writer allocation.
        training_fraction: Fraction of writers assigned to training.
        validation_fraction: Fraction assigned to validation.
            Remaining writers are assigned to testing.

    Returns:
        Writer-disjoint partitions and classified test subsets.

    Raises:
        ValueError: If records or partition settings are invalid.
    """
    if not records:
        raise ValueError("No eligible records provided")

    if (
        not 0 < training_fraction < 1
        or not 0 < validation_fraction < 1
        or training_fraction + validation_fraction >= 1
    ):
        raise ValueError("Invalid partition fractions")

    record_names = {
        record["record_name"]
        for record in records
    }

    if len(record_names) != len(records):
        raise ValueError("Duplicate record names detected")

    trajectory_hashes = {
        record["trajectory_sha256"]
        for record in records
    }

    if len(trajectory_hashes) != len(records):
        raise ValueError("Duplicate trajectories detected")

    # Sorting ensures allocation is independent of manifest ordering.
    writer_ids = sorted({
        record["writer_id"]
        for record in records
    })

    random_generator = random.Random(random_seed)
    random_generator.shuffle(writer_ids)

    number_of_writers = len(writer_ids)

    number_of_training_writers = int(
        number_of_writers * training_fraction
    )

    number_of_validation_writers = int(
        number_of_writers * validation_fraction
    )

    validation_boundary = (
        number_of_training_writers + number_of_validation_writers
    )

    training_writers = set(
        writer_ids[:number_of_training_writers]
    )

    validation_writers = set(
        writer_ids[number_of_training_writers:validation_boundary]
    )

    testing_writers = set(
        writer_ids[validation_boundary:]
    )

    if not all([
        training_writers,
        validation_writers,
        testing_writers
    ]):
        raise ValueError("Each partition must contain at least one writer")

    ordered_records = sorted(
        records,
        key=lambda record: (record["writer_id"], record["sample_id"])
    )

    training = tuple(
        record
        for record in ordered_records
        if record["writer_id"] in training_writers
    )

    validation = tuple(
        record
        for record in ordered_records
        if record["writer_id"] in validation_writers
    )

    testing = tuple(
        record
        for record in ordered_records
        if record["writer_id"] in testing_writers
    )

    training_texts = get_text_prompts(training)
    validation_texts = get_text_prompts(validation)

    # Test classifications are mutually exclusive.
    familiar_text_testing = tuple(
        record
        for record in testing
        if record["text"] in training_texts
    )

    validation_only_text_testing = tuple(
        record
        for record in testing
        if record["text"] not in training_texts
        and record["text"] in validation_texts
    )

    unseen_text_testing = tuple(
        record
        for record in testing
        if record["text"] not in training_texts
        and record["text"] not in validation_texts
    )

    return DatasetPartitions(
        training=training,
        validation=validation,
        testing=testing,
        familiar_text_testing=familiar_text_testing,
        validation_only_text_testing=(validation_only_text_testing),
        unseen_text_testing=unseen_text_testing,
        random_seed=random_seed
    )


def summarize_partition(
    records: tuple[RecordMetadata, ...]
) -> dict[str, int]:
    """Calculate aggregate characteristics of a partition."""
    return {
        "records": len(records),
        "writers": len(get_writer_ids(records)),
        "distinct_texts": len(get_text_prompts(records)),
        "distinct_characters": len(get_character_coverage(records))
    }


def validate_dataset_partitions(
    partitions: DatasetPartitions,
    original_records: list[RecordMetadata]
) -> dict[str, bool]:
    """Verify partition isolation, coverage, and record conservation.

    Args:
        partitions: Generated dataset partitions.
        original_records: Complete eligible record collection.

    Returns:
        Named acceptance checks and their results.
    """
    primary_partitions = (
        partitions.training,
        partitions.validation,
        partitions.testing
    )

    writer_sets = [
        get_writer_ids(records)
        for records in primary_partitions
    ]

    record_name_sets = [
        {
            record["record_name"]
            for record in records
        }
        for records in primary_partitions
    ]

    trajectory_hash_sets = [
        {
            record["trajectory_sha256"]
            for record in records
        }
        for records in primary_partitions
    ]

    partition_pairs = (
        (0, 1),
        (0, 2),
        (1, 2)
    )

    original_record_names = {
        record["record_name"]
        for record in original_records
    }

    original_character_coverage = {
        character
        for record in original_records
        for character in record["text"]
    }

    training_character_coverage = set(
        get_character_coverage(partitions.training)
    )

    development_texts = (
        get_text_prompts(partitions.training)
        | get_text_prompts(partitions.validation)
    )

    unseen_test_texts = get_text_prompts(
        partitions.unseen_text_testing
    )

    test_subsets = (
        partitions.familiar_text_testing,
        partitions.validation_only_text_testing,
        partitions.unseen_text_testing
    )

    test_subset_names = [
        {
            record["record_name"]
            for record in records
        }
        for records in test_subsets
    ]

    return {
        "no_writer_overlap": all(
            writer_sets[first].isdisjoint(
                writer_sets[second]
            )
            for first, second in partition_pairs
        ),
        "no_record_overlap": all(
            record_name_sets[first].isdisjoint(
                record_name_sets[second]
            )
            for first, second in partition_pairs
        ),
        "no_trajectory_overlap": all(
            trajectory_hash_sets[first].isdisjoint(
                trajectory_hash_sets[second]
            )
            for first, second in partition_pairs
        ),
        "all_records_preserved": (
            set.union(*record_name_sets)
            == original_record_names
            and sum(
                len(records)
                for records in primary_partitions
            ) == len(original_records)
        ),
        "complete_training_character_coverage": (
            training_character_coverage
            == original_character_coverage
        ),
        "familiar_text_testing_available": bool(
            partitions.familiar_text_testing
        ),
        "unseen_text_testing_available": bool(
            partitions.unseen_text_testing
        ),
        "no_unseen_text_exposure": (
            unseen_test_texts.isdisjoint(
                development_texts
            )
        ),
        "test_subsets_are_disjoint": all(
            test_subset_names[first].isdisjoint(
                test_subset_names[second]
            )
            for first, second in partition_pairs
        ),
        "all_test_records_classified": (
            set.union(*test_subset_names)
            == record_name_sets[2]
            and sum(
                len(records)
                for records in test_subsets
            ) == len(partitions.testing)
        ),
    }
