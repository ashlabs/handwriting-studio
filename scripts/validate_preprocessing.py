
"""Fit and validate handwriting trajectory preprocessing.

Normalization parameters are calculated exclusively from training
records. The fitted parameters are then applied consistently to
training, validation, and test trajectories.

The script verifies numerical correctness, stroke preservation,
sequence termination, and coordinate reconstruction.

Record-level handwriting data is not included in aggregate reports.
"""

import hashlib
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from handwriting_studio.dataset_decoder import (
    decode_handwriting_record
)
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
    fit_normalization_parameters,
    preprocess_trajectory,
    reconstruct_trajectory
)


ARCHIVE_PATH = Path("data/raw/refined_BRUSH.zip")

PARTITION_DIRECTORY = Path("data/processed/partitions")

PARTITION_REPORT_PATH = Path("reports/dataset_partitioning/summary.json")

REPORT_DIRECTORY = Path("reports/trajectory_preprocessing")

NORMALIZATION_PATH = Path("configs/normalization.json")

EXPECTED_SHARED_SCALE = 32.35177095500794
RECONSTRUCTION_TOLERANCE = 0.001
NORMALIZATION_TOLERANCE = 1e-6

EXPECTED_PARTITION_COUNTS = {
    "training": 22162,
    "validation": 2747,
    "testing": 2726
}


def save_json(
    output_path: Path,
    content: object
) -> None:
    """Write JSON content in a deterministic representation."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(
            content,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )


def calculate_file_fingerprint(
    file_path: Path
) -> str:
    """Calculate the SHA-256 fingerprint of a file."""
    return hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()


def load_partition(
    partition_name: str,
    expected_fingerprint: str
) -> list[dict]:
    """Load a partition after verifying its frozen fingerprint.

    Raises:
        ValueError: If the partition fingerprint or record count
            differs from the established dataset configuration.
    """
    partition_path = PARTITION_DIRECTORY/ f"{partition_name}.json"

    actual_fingerprint = calculate_file_fingerprint(partition_path)

    if actual_fingerprint != expected_fingerprint:
        raise ValueError(
            f"Partition fingerprint mismatch: {partition_name}"
        )

    with partition_path.open(
        encoding="utf-8"
    ) as partition_file:
        records = json.load(partition_file)

    if len(records) != EXPECTED_PARTITION_COUNTS[
        partition_name
    ]:
        raise ValueError(
            f"Unexpected record count: {partition_name}"
        )

    return records


def iterate_drawings(
    archive: zipfile.ZipFile,
    records: list[dict]
) -> Iterator[NDArray[np.float64]]:
    """Yield verified drawings without retaining the entire dataset.

    Each decoded drawing is compared with its manifest metadata
    and original trajectory fingerprint.
    """
    for metadata in records:
        record = decode_handwriting_record(
            archive.read(metadata["record_name"])
        )

        if record.text != metadata["text"]:
            raise ValueError(
                "Record text differs from manifest"
            )

        if len(record.drawing) != metadata[
            "number_of_points"
        ]:
            raise ValueError(
                "Record point count differs from manifest"
            )

        trajectory_fingerprint = hashlib.sha256(
            record.drawing.tobytes()
        ).hexdigest()

        if trajectory_fingerprint != metadata[
            "trajectory_sha256"
        ]:
            raise ValueError(
                "Trajectory fingerprint mismatch"
            )

        yield record.drawing


def validate_partition_preprocessing(
    archive: zipfile.ZipFile,
    records: list[dict],
    normalization: NormalizationParameters,
    partition_name: str
) -> dict:
    """Validate preprocessing and reconstruction for a partition.

    Normalization parameters are supplied by the training-only
    fitting stage and are not modified during validation.

    Returns:
        Aggregate numerical and structural validation results.
    """
    maximum_reconstruction_error = 0.0
    absolute_error_sum = 0.0
    coordinate_count = 0

    squared_normalized_sum = 0.0
    movement_coordinate_count = 0

    processed_records = 0
    finite_feature_records = 0
    valid_feature_shape_records = 0
    preserved_stroke_records = 0
    valid_termination_records = 0
    successful_reconstruction_records = 0
    preserved_source_records = 0

    for record_index, drawing in enumerate(
        iterate_drawings(archive, records),
        start=1
    ):
        original_drawing = drawing.copy()

        trajectory = preprocess_trajectory(
            drawing,
            normalization
        )

        features = trajectory.features

        reconstructed_drawing = reconstruct_trajectory(
            trajectory,
            normalization,
        )

        processed_records += 1

        if np.isfinite(features).all():
            finite_feature_records += 1

        if (
            features.shape == (len(drawing), 4)
            and features.dtype == np.float32
        ):
            valid_feature_shape_records += 1

        if np.array_equal(
            features[:, 2],
            drawing[:, 2]
        ) and np.array_equal(
            reconstructed_drawing[:, 2],
            drawing[:, 2]
        ):
            preserved_stroke_records += 1

        if (
            np.all(features[:-1, 3] == 0)
            and features[-1, 3] == 1
            and features[-1, 2] == 1
        ):
            valid_termination_records += 1

        if np.array_equal(drawing, original_drawing):
            preserved_source_records += 1

        coordinate_errors = np.abs(
            reconstructed_drawing[:, :2]
            - drawing[:, :2]
        )

        record_maximum_error = float(
            coordinate_errors.max()
        )

        maximum_reconstruction_error = max(
            maximum_reconstruction_error,
            record_maximum_error
        )

        absolute_error_sum += float(
            coordinate_errors.sum()
        )

        coordinate_count += coordinate_errors.size

        if (
            record_maximum_error
            <= RECONSTRUCTION_TOLERANCE
        ):
            successful_reconstruction_records += 1

        # Exclude the artificial initial zero displacement.
        normalized_movements = features[
            1:, :2
        ].astype(np.float64)

        squared_normalized_sum += float(
            np.square(normalized_movements).sum()
        )

        movement_coordinate_count += (
            normalized_movements.size
        )

        if record_index % 5000 == 0:
            print(
                f"{partition_name}: "
                f"{record_index:,} / {len(records):,}",
                flush=True
            )

    return {
        "records": processed_records,
        "finite_feature_records": finite_feature_records,
        "valid_feature_shape_records": valid_feature_shape_records,
        "preserved_stroke_records": preserved_stroke_records,
        "valid_termination_records": valid_termination_records,
        "successful_reconstruction_records": successful_reconstruction_records,
        "preserved_source_records": preserved_source_records,
        "maximum_absolute_coordinate_error": maximum_reconstruction_error,
        "mean_absolute_coordinate_error": absolute_error_sum / coordinate_count,
        "normalized_movement_rms": float(
            np.sqrt(squared_normalized_sum/ movement_coordinate_count)
        ),
        "pen_movements": (
            movement_coordinate_count // 2
        )
    }


def main() -> None:
    """Fit normalization and validate all primary partitions."""
    with PARTITION_REPORT_PATH.open(
        encoding="utf-8"
    ) as report_file:
        partition_report = json.load(report_file)

    partition_fingerprints = partition_report["partition_manifest_sha256"]

    training_records = load_partition(
        "training",
        partition_fingerprints["training"]
    )

    print("=== FIT TRAINING NORMALIZATION ===")
    print("Training records:", len(training_records))

    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        normalization = fit_normalization_parameters(
            iterate_drawings(
                archive,
                training_records
            )
        )

        print("Shared scale:", normalization.shared_scale)

        print("\n=== VALIDATE PREPROCESSING ===")

        partition_results = {}

        for partition_name in EXPECTED_PARTITION_COUNTS:
            records = load_partition(
                partition_name,
                partition_fingerprints[partition_name]
            )

            partition_results[partition_name] = (
                validate_partition_preprocessing(
                    archive=archive,
                    records=records,
                    normalization=normalization,
                    partition_name=partition_name
                )
            )

            print(
                f"{partition_name}: "
                f"{len(records):,} records validated",
                flush=True
            )

    acceptance_checks = {
        "shared_scale_matches_inspection": bool(
            np.isclose(
                normalization.shared_scale,
                EXPECTED_SHARED_SCALE,
                rtol=0,
                atol=1e-9
            )
        ),
        "training_normalized_rms_is_one": bool(
            np.isclose(
                partition_results["training"][
                    "normalized_movement_rms"
                ],
                1.0,
                rtol=0,
                atol=NORMALIZATION_TOLERANCE
            )
        ),
        "all_eligible_records_processed": (
            sum(
                result["records"]
                for result in partition_results.values()
            ) == 27635
        )
    }

    validation_fields = (
        "finite_feature_records",
        "valid_feature_shape_records",
        "preserved_stroke_records",
        "valid_termination_records",
        "successful_reconstruction_records",
        "preserved_source_records"
    )

    for partition_name, result in partition_results.items():
        acceptance_checks[
            f"{partition_name}_record_count_matches"
        ] = (
            result["records"]
            == EXPECTED_PARTITION_COUNTS[partition_name]
        )

        for field_name in validation_fields:
            acceptance_checks[
                f"{partition_name}_{field_name}"
            ] = (
                result[field_name]
                == result["records"]
            )

    normalization_configuration = {
        "method": "shared_root_mean_square",
        "shared_scale": normalization.shared_scale,
        "fitted_partition": "training",
        "fitted_record_count": len(training_records),
        "training_manifest_sha256":
            partition_fingerprints["training"],
        "initial_zero_displacement_excluded": True,
        "feature_dtype": "float32",
        "feature_order": [
            "delta_x",
            "delta_y",
            "stroke_end",
            "sequence_end"
        ]
    }

    summary = {
        "normalization": normalization_configuration,
        "reconstruction_tolerance":
            RECONSTRUCTION_TOLERANCE,
        "partitions": partition_results,
        "acceptance_checks": acceptance_checks
    }

    print("\n=== PREPROCESSING SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\n=== ACCEPTANCE CHECKS ===")

    for check_name, passed in (
        acceptance_checks.items()
    ):
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {check_name}")

    if not all(acceptance_checks.values()):
        raise SystemExit(
            "Preprocessing validation failed"
        )

    save_json(
        NORMALIZATION_PATH,
        normalization_configuration
    )

    save_json(
        REPORT_DIRECTORY / "summary.json",
        summary
    )

    print("\nNormalization:", NORMALIZATION_PATH)
    print("Report directory:", REPORT_DIRECTORY)


if __name__ == "__main__":
    main()
