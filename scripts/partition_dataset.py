
"""Generate and verify reproducible handwriting dataset partitions.

Record-level partition manifests are stored in the local processed-data
directory. Aggregate statistics and manifest fingerprints are stored
separately for reproducibility and version control.
"""

import argparse
import hashlib
import json
from pathlib import Path

from handwriting_studio.dataset_partitioning import (
    create_dataset_partitions,
    get_character_coverage,
    summarize_partition,
    validate_dataset_partitions,
)


DEFAULT_MANIFEST_PATH = Path(
    "data/processed/validation/eligible_records.json"
)

DEFAULT_OUTPUT_DIRECTORY = Path(
    "data/processed/partitions"
)

DEFAULT_REPORT_DIRECTORY = Path(
    "reports/dataset_partitioning"
)

RANDOM_SEED = 42
TRAINING_FRACTION = 0.8
VALIDATION_FRACTION = 0.1

EXPECTED_RECORD_COUNT = 27635

EXPECTED_WRITER_COUNTS = {
    "training": 136,
    "validation": 17,
    "testing": 17,
}

EXPECTED_PARTITION_COUNTS = {
    "training": 22162,
    "validation": 2747,
    "testing": 2726,
    "familiar_text_testing": 2464,
    "validation_only_text_testing": 6,
    "unseen_text_testing": 256,
}


def save_json(
    output_path: Path,
    content: object,
) -> None:
    """Write JSON content using a deterministic representation."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    serialized_content = json.dumps(
        content,
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    ) + "\n"

    output_path.write_bytes(
        serialized_content.encode("utf-8")
    )


def calculate_file_fingerprint(
    file_path: Path,
) -> str:
    """Calculate the SHA-256 fingerprint of a file."""
    return hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()


def generate_partitions(
    manifest_path: Path,
    output_directory: Path,
    report_directory: Path,
) -> dict:
    """Generate, validate, and persist dataset partitions.

    Args:
        manifest_path: Validated eligible-record manifest.
        output_directory: Local partition manifest directory.
        report_directory: Aggregate partition report directory.

    Returns:
        Aggregate partition statistics and acceptance results.

    Raises:
        ValueError: If the input or generated partitions do not
            satisfy the established acceptance criteria.
    """
    with manifest_path.open(
        encoding="utf-8"
    ) as manifest_file:
        records = json.load(manifest_file)

    if len(records) != EXPECTED_RECORD_COUNT:
        raise ValueError(
            "Unexpected eligible record count: "
            f"{len(records)}"
        )

    partitions = create_dataset_partitions(
        records=records,
        random_seed=RANDOM_SEED,
        training_fraction=TRAINING_FRACTION,
        validation_fraction=VALIDATION_FRACTION,
    )

    partition_collections = {
        "training": partitions.training,
        "validation": partitions.validation,
        "testing": partitions.testing,
        "familiar_text_testing":
            partitions.familiar_text_testing,
        "validation_only_text_testing":
            partitions.validation_only_text_testing,
        "unseen_text_testing":
            partitions.unseen_text_testing,
    }

    partition_statistics = {
        partition_name: summarize_partition(
            partition_records
        )
        for partition_name, partition_records
        in partition_collections.items()
    }

    acceptance_checks = validate_dataset_partitions(
        partitions,
        records,
    )

    for partition_name, expected_writer_count in (
        EXPECTED_WRITER_COUNTS.items()
    ):
        acceptance_checks[
            f"{partition_name}_writer_count_matches"
        ] = (
            partition_statistics[partition_name]["writers"]
            == expected_writer_count
        )

    for partition_name, expected_record_count in (
        EXPECTED_PARTITION_COUNTS.items()
    ):
        acceptance_checks[
            f"{partition_name}_record_count_matches"
        ] = (
            len(partition_collections[partition_name])
            == expected_record_count
        )

    # Confirm that repeated allocation produces identical partitions.
    repeated_partitions = create_dataset_partitions(
        records=records,
        random_seed=RANDOM_SEED,
        training_fraction=TRAINING_FRACTION,
        validation_fraction=VALIDATION_FRACTION,
    )

    acceptance_checks["deterministic_partitioning"] = (
        partitions == repeated_partitions
    )

    acceptance_checks["training_character_count_matches"] = (
        partition_statistics["training"][
            "distinct_characters"
        ] == 86
    )

    failed_checks = [
        check_name
        for check_name, passed in acceptance_checks.items()
        if not passed
    ]

    if failed_checks:
        raise ValueError(
            "Partition acceptance checks failed: "
            + ", ".join(failed_checks)
        )

    manifest_fingerprints = {}

    for partition_name, partition_records in (
        partition_collections.items()
    ):
        partition_path = (
            output_directory / f"{partition_name}.json"
        )

        save_json(
            partition_path,
            list(partition_records),
        )

        manifest_fingerprints[partition_name] = (
            calculate_file_fingerprint(partition_path)
        )

    training_character_counts = get_character_coverage(
        partitions.training
    )

    unseen_character_counts = get_character_coverage(
        partitions.unseen_text_testing
    )

    missing_unseen_characters = sorted(
        set(training_character_counts)
        - set(unseen_character_counts)
    )

    summary = {
        "configuration": {
            "training_representation": "resample20",
            "random_seed": RANDOM_SEED,
            "training_fraction": TRAINING_FRACTION,
            "validation_fraction": VALIDATION_FRACTION,
            "testing_fraction": 0.1,
        },
        "eligible_record_count": len(records),
        "input_manifest_sha256":
            calculate_file_fingerprint(manifest_path),
        "partitions": partition_statistics,
        "missing_unseen_text_characters":
            missing_unseen_characters,
        "partition_manifest_sha256":
            manifest_fingerprints,
        "acceptance_checks": acceptance_checks,
    }

    save_json(
        report_directory / "summary.json",
        summary,
    )

    save_json(
        report_directory / "character_coverage.json",
        {
            partition_name: dict(
                sorted(
                    get_character_coverage(
                        partition_records
                    ).items()
                )
            )
            for partition_name, partition_records
            in partition_collections.items()
        },
    )

    return summary


def main() -> None:
    """Generate dataset partitions from the command line."""
    argument_parser = argparse.ArgumentParser(
        description=(
            "Generate validated writer-disjoint "
            "handwriting dataset partitions."
        )
    )

    argument_parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
    )

    argument_parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    argument_parser.add_argument(
        "--report-directory",
        type=Path,
        default=DEFAULT_REPORT_DIRECTORY,
    )

    arguments = argument_parser.parse_args()

    summary = generate_partitions(
        manifest_path=arguments.manifest,
        output_directory=arguments.output_directory,
        report_directory=arguments.report_directory,
    )

    print("=== DATASET PARTITION SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\n=== ACCEPTANCE CHECKS ===")

    for check_name, passed in (
        summary["acceptance_checks"].items()
    ):
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {check_name}")

    print(
        "\nLocal partition manifests:",
        arguments.output_directory,
    )

    print(
        "Aggregate reports:",
        arguments.report_directory,
    )


if __name__ == "__main__":
    main()
