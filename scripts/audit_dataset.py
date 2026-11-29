
"""Audit original and Resample20 handwriting records.

Original records are validated before their corresponding resampled
representations are considered for inclusion. Invalid original records
and invalid derived representations are excluded.

The audit produces aggregate validation statistics and a local manifest
of eligible handwriting records.

No pickle reconstruction instructions are executed.
"""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from handwriting_studio.dataset_decoder import (
    DatasetDecodingError,
    HandwritingRecord,
    decode_handwriting_record
)
from handwriting_studio.dataset_validator import (
    validate_handwriting_record
)


ORIGINAL_RECORD_PATTERN = re.compile(
    r"BRUSH/(\d+)/(\d+)"
)

EXPECTED_ORIGINAL_RECORD_COUNT = 27649
EXPECTED_VALID_ORIGINAL_COUNT = 27639
MINIMUM_VALID_PERCENTAGE = 95.0

DEFAULT_ARCHIVE_PATH = Path(
    "data/raw/refined_BRUSH.zip"
)

DEFAULT_MANIFEST_DIRECTORY = Path(
    "data/processed/validation"
)

DEFAULT_REPORT_DIRECTORY = Path(
    "reports/dataset_validation"
)


def calculate_statistics(
    values: list[int]
) -> dict[str, int | float]:
    """Calculate descriptive statistics for numerical observations."""
    if not values:
        return {}

    numerical_values = np.asarray(values)

    return {
        "min": int(numerical_values.min()),
        "p50": float(np.percentile(numerical_values, 50)),
        "p90": float(np.percentile(numerical_values, 90)),
        "p95": float(np.percentile(numerical_values, 95)),
        "p99": float(np.percentile(numerical_values, 99)),
        "max": int(numerical_values.max()),
        "mean": float(numerical_values.mean())
    }


def save_json(
    output_path: Path,
    content: object
) -> None:
    """Write JSON content using a consistent, readable format."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as output_file:
        json.dump(
            content,
            output_file,
            indent=2,
            ensure_ascii=False
        )
        output_file.write("\n")


def read_validated_record(
    archive: zipfile.ZipFile,
    record_name: str
) -> tuple[HandwritingRecord | None, tuple[str, ...]]:
    """Read, decode, and validate a handwriting record.

    Args:
        archive: Open BRUSH dataset archive.
        record_name: Archive member identifying the handwriting record.

    Returns:
        Decoded record and an empty issue tuple when validation succeeds.
        Otherwise, returns None and the detected issue identifiers.
    """
    try:
        payload = archive.read(record_name)
    except KeyError:
        return None, ("missing_record")

    try:
        record = decode_handwriting_record(payload)
    except DatasetDecodingError:
        return None, ("decode_error")

    validation_result = validate_handwriting_record(record)

    if not validation_result.is_valid:
        return None, validation_result.issues

    return record, ()


def audit_dataset(
    archive_path: Path,
    manifest_directory: Path,
    report_directory: Path
) -> dict:
    """Audit original and Resample20 handwriting representations.

    Original records must pass validation before their corresponding
    Resample20 records are evaluated. Derived records must contain the
    same target text as their original representations.

    Args:
        archive_path: Path to the BRUSH ZIP archive.
        manifest_directory: Directory for local record-level results.
        report_directory: Directory for aggregate audit statistics.

    Returns:
        Dictionary containing aggregate audit results.
    """
    counts = Counter()
    original_issues = Counter()
    resampled_issues = Counter()

    character_counts = Counter()
    character_writers = defaultdict(set)
    writer_counts = Counter()
    text_counts = Counter()
    trajectory_hashes = Counter()

    original_sequence_lengths = []
    resampled_sequence_lengths = []
    text_lengths = []
    stroke_counts = []

    eligible_records = []
    excluded_records = []

    with zipfile.ZipFile(archive_path) as archive:
        original_names = sorted(
            (
                name
                for name in archive.namelist()
                if ORIGINAL_RECORD_PATTERN.fullmatch(name)
            ),
            key=lambda name: tuple(
                int(value)
                for value in ORIGINAL_RECORD_PATTERN
                .fullmatch(name)
                .groups()
            ),
        )

        if len(original_names) != len(set(original_names)):
            raise ValueError(
                "Duplicate original archive member names detected"
            )

        counts["original_records"] = len(original_names)

        print("=== BRUSH DATASET AUDIT ===")
        print(
            "Original records:",
            counts["original_records"],
        )

        for record_index, original_name in enumerate(
            original_names,
            start=1
        ):
            record_match = ORIGINAL_RECORD_PATTERN.fullmatch(
                original_name
            )

            writer_id = int(record_match.group(1))
            sample_id = int(record_match.group(2))

            original_record, issues = read_validated_record(
                archive,
                original_name
            )

            if original_record is None:
                counts["invalid_original_records"] += 1
                original_issues.update(issues)

                excluded_records.append({
                    "writer_id": writer_id,
                    "sample_id": sample_id,
                    "record_name": original_name,
                    "representation": "original",
                    "issues": list(issues)
                })

            else:
                counts["valid_original_records"] += 1

                original_sequence_lengths.append(
                    len(original_record.drawing)
                )

                resampled_name = (
                    f"{original_name}_resample20"
                )

                counts["resample20_candidates"] += 1

                resampled_record, issues = read_validated_record(
                    archive,
                    resampled_name
                )

                if (
                    resampled_record is not None
                    and resampled_record.text
                    != original_record.text
                ):
                    resampled_record = None
                    issues = ("target_text_mismatch",)

                if resampled_record is None:
                    counts["invalid_resample20_records"] += 1
                    resampled_issues.update(issues)

                    excluded_records.append({
                        "writer_id": writer_id,
                        "sample_id": sample_id,
                        "record_name": resampled_name,
                        "representation": "resample20",
                        "issues": list(issues)
                    })

                else:
                    counts["valid_resample20_records"] += 1

                    text = resampled_record.text
                    drawing = resampled_record.drawing

                    number_of_points = len(drawing)

                    number_of_strokes = int(
                        np.sum(drawing[:, 2] == 1)
                    )

                    trajectory_digest = hashlib.sha256(
                        drawing.tobytes()
                    ).hexdigest()

                    trajectory_hashes[trajectory_digest] += 1

                    character_counts.update(text)
                    writer_counts[writer_id] += 1
                    text_counts[text] += 1

                    for character in set(text):
                        character_writers[character].add(
                            writer_id
                        )

                    resampled_sequence_lengths.append(
                        number_of_points
                    )

                    text_lengths.append(len(text))
                    stroke_counts.append(number_of_strokes)

                    eligible_records.append({
                        "writer_id": writer_id,
                        "sample_id": sample_id,
                        "original_record_name": original_name,
                        "record_name": resampled_name,
                        "text": text,
                        "number_of_points": number_of_points,
                        "number_of_characters": len(text),
                        "number_of_strokes": number_of_strokes,
                        "trajectory_sha256": trajectory_digest
                    })

            if record_index % 2000 == 0:
                print(
                    f"Processed: {record_index:,} / "
                    f"{len(original_names):,}",
                    flush=True
                )

    original_valid_percentage = (
        100
        * counts["valid_original_records"]
        / max(counts["original_records"], 1)
    )

    resampled_valid_percentage = (
        100
        * counts["valid_resample20_records"]
        / max(counts["resample20_candidates"], 1)
    )

    summary = {
        "training_representation": "resample20",
        "counts": {
            "original_records": counts["original_records"],
            "valid_original_records": counts["valid_original_records"],
            "invalid_original_records": counts["invalid_original_records"],
            "resample20_candidates": counts["resample20_candidates"],
            "valid_resample20_records": counts["valid_resample20_records"],
            "invalid_resample20_records": counts["invalid_resample20_records"],
        },
        "original_valid_percentage": original_valid_percentage,
        "resample20_valid_percentage": resampled_valid_percentage,
        "original_validation_issues": dict(original_issues),
        "resample20_validation_issues": dict(resampled_issues),
        "eligible_writers": len(writer_counts),
        "distinct_characters": len(character_counts),
        "distinct_texts": len(text_counts),
        "distinct_trajectories": len(trajectory_hashes),
        "duplicate_trajectories": sum(
            count - 1
            for count in trajectory_hashes.values()
        ),
        "original_sequence_length_statistics":
            calculate_statistics(original_sequence_lengths),
        "resample20_sequence_length_statistics":
            calculate_statistics(resampled_sequence_lengths),
        "text_length_statistics": calculate_statistics(text_lengths),
        "stroke_count_statistics": calculate_statistics(stroke_counts),
        "acceptance_checks": {
            "original_record_count_matches":
                counts["original_records"]
                == EXPECTED_ORIGINAL_RECORD_COUNT,
            "original_valid_count_matches":
                counts["valid_original_records"]
                == EXPECTED_VALID_ORIGINAL_COUNT,
            "resample20_validity_threshold_met":
                resampled_valid_percentage
                >= MINIMUM_VALID_PERCENTAGE,
            "all_writers_retained":
                len(writer_counts) == 170,
            "no_exact_duplicate_trajectories":
                all(
                    count == 1
                    for count in trajectory_hashes.values()
                )
        }
    }

    # Record-level information remains in the ignored processed-data
    # directory and is excluded from version control.
    save_json(
        manifest_directory / "eligible_records.json",
        eligible_records
    )

    save_json(
        manifest_directory / "excluded_records.json",
        excluded_records
    )

    # Aggregate statistics are retained for reproducibility.
    save_json(
        report_directory / "summary.json",
        summary
    )

    save_json(
        report_directory / "writer_counts.json",
        dict(sorted(writer_counts.items()))
    )

    save_json(
        report_directory / "character_coverage.json",
        [
            {
                "character": character,
                "count": character_counts[character],
                "writers": len(character_writers[character])
            }
            for character in sorted(character_counts)
        ]
    )

    return summary


def main() -> None:
    """Execute the dataset audit from the command line."""
    argument_parser = argparse.ArgumentParser(
        description="Validate BRUSH handwriting records."
    )

    argument_parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE_PATH
    )

    argument_parser.add_argument(
        "--manifest-directory",
        type=Path,
        default=DEFAULT_MANIFEST_DIRECTORY
    )

    argument_parser.add_argument(
        "--report-directory",
        type=Path,
        default=DEFAULT_REPORT_DIRECTORY
    )

    arguments = argument_parser.parse_args()

    if not arguments.archive.is_file():
        raise FileNotFoundError(
            f"Dataset archive not found: {arguments.archive}"
        )

    summary = audit_dataset(
        archive_path=arguments.archive,
        manifest_directory=arguments.manifest_directory,
        report_directory=arguments.report_directory
    )

    print("\n=== AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\n=== ACCEPTANCE CHECKS ===")

    for check_name, passed in summary[
        "acceptance_checks"
    ].items():
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {check_name}")

    print("\nLocal manifests:", arguments.manifest_directory)
    print("Aggregate reports:", arguments.report_directory)

    if not all(summary["acceptance_checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
