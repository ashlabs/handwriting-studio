
"""Prepare local model-ready handwriting dataset caches.

Frozen partition manifests, tokenizer configuration, and normalization
parameters are used to transform handwriting records into paired
text token and trajectory sequences.

Processed arrays are stored in non-pickle NumPy archives. Record-level
dataset content remains within the ignored processed-data directory.
"""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from handwriting_studio.character_tokenizer import (
    CharacterTokenizer,
)
from handwriting_studio.dataset_decoder import (
    decode_handwriting_record,
)
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
    preprocess_trajectory,
)


ARCHIVE_PATH = Path(
    "data/raw/refined_BRUSH.zip"
)

PARTITION_DIRECTORY = Path(
    "data/processed/partitions"
)

PARTITION_REPORT_PATH = Path(
    "reports/dataset_partitioning/summary.json"
)

TOKENIZER_PATH = Path(
    "configs/tokenizer.json"
)

NORMALIZATION_PATH = Path(
    "configs/normalization.json"
)

CACHE_DIRECTORY = Path(
    "data/processed/model_ready"
)

REPORT_PATH = Path(
    "reports/training_data_preparation/summary.json"
)

EXPECTED_PARTITION_COUNTS = {
    "training": 22162,
    "validation": 2747,
    "testing": 2726,
}


def calculate_file_fingerprint(
    file_path: Path,
) -> str:
    """Calculate the SHA-256 fingerprint of a file."""
    return hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()


def load_json(file_path: Path) -> dict | list:
    """Load JSON content from a local file."""
    with file_path.open(
        encoding="utf-8"
    ) as input_file:
        return json.load(input_file)


def prepare_partition(
    archive: zipfile.ZipFile,
    partition_name: str,
    expected_fingerprint: str,
    tokenizer: CharacterTokenizer,
    normalization: NormalizationParameters,
) -> dict:
    """Transform a frozen partition into packed numerical arrays.

    Variable-length token and trajectory sequences are concatenated
    into contiguous arrays. Offset arrays identify the start and
    end of each individual sample.

    Args:
        archive: Open BRUSH handwriting archive.
        partition_name: Name of the dataset partition.
        expected_fingerprint: Frozen manifest fingerprint.
        tokenizer: Previously fitted character tokenizer.
        normalization: Previously fitted normalization parameters.

    Returns:
        Aggregate cache preparation statistics.
    """
    manifest_path = (
        PARTITION_DIRECTORY
        / f"{partition_name}.json"
    )

    if (
        calculate_file_fingerprint(manifest_path)
        != expected_fingerprint
    ):
        raise ValueError(
            f"Manifest fingerprint mismatch: {partition_name}"
        )

    records = load_json(manifest_path)

    if len(records) != EXPECTED_PARTITION_COUNTS[
        partition_name
    ]:
        raise ValueError(
            f"Unexpected record count: {partition_name}"
        )

    token_sequences = []
    trajectory_sequences = []

    token_offsets = [0]
    trajectory_offsets = [0]

    for record_index, metadata in enumerate(
        records,
        start=1,
    ):
        record = decode_handwriting_record(
            archive.read(metadata["record_name"])
        )

        if record.text != metadata["text"]:
            raise ValueError(
                "Record text does not match manifest"
            )

        if len(record.drawing) != metadata[
            "number_of_points"
        ]:
            raise ValueError(
                "Trajectory length does not match manifest"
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

        token_ids = np.asarray(
            tokenizer.encode(record.text),
            dtype=np.int64,
        )

        trajectory = preprocess_trajectory(
            record.drawing,
            normalization,
        )

        token_sequences.append(token_ids)

        trajectory_sequences.append(
            trajectory.features
        )

        token_offsets.append(
            token_offsets[-1] + len(token_ids)
        )

        trajectory_offsets.append(
            trajectory_offsets[-1]
            + len(trajectory.features)
        )

        if record_index % 5000 == 0:
            print(
                f"{partition_name}: "
                f"{record_index:,} / {len(records):,}",
                flush=True,
            )

    packed_tokens = np.concatenate(
        token_sequences,
        axis=0,
    )

    packed_trajectories = np.concatenate(
        trajectory_sequences,
        axis=0,
    )

    token_offset_array = np.asarray(
        token_offsets,
        dtype=np.int64,
    )

    trajectory_offset_array = np.asarray(
        trajectory_offsets,
        dtype=np.int64,
    )

    token_lengths = np.diff(token_offset_array)

    trajectory_lengths = np.diff(
        trajectory_offset_array
    )

    acceptance_checks = {
        "record_count_matches": (
            len(token_lengths)
            == len(trajectory_lengths)
            == len(records)
        ),
        "token_count_matches": (
            token_offset_array[-1]
            == len(packed_tokens)
        ),
        "trajectory_count_matches": (
            trajectory_offset_array[-1]
            == len(packed_trajectories)
        ),
        "token_lengths_are_positive": bool(
            np.all(token_lengths > 0)
        ),
        "trajectory_lengths_are_positive": bool(
            np.all(trajectory_lengths > 0)
        ),
        "trajectory_feature_shape_matches": (
            packed_trajectories.ndim == 2
            and packed_trajectories.shape[1] == 4
        ),
        "trajectory_features_are_finite": bool(
            np.isfinite(
                packed_trajectories
            ).all()
        ),
        "token_dtype_matches": (
            packed_tokens.dtype == np.int64
        ),
        "trajectory_dtype_matches": (
            packed_trajectories.dtype == np.float32
        ),
        "token_identifiers_are_valid": bool(
            np.all(packed_tokens >= 0)
            and np.all(
                packed_tokens
                < tokenizer.vocabulary_size
            )
        ),
    }

    # Confirm that all acceptance values are Python booleans.
    acceptance_checks = {
        name: bool(passed)
        for name, passed in acceptance_checks.items()
    }

    failed_checks = [
        name
        for name, passed in acceptance_checks.items()
        if not passed
    ]

    if failed_checks:
        raise ValueError(
            f"{partition_name} preparation failed: "
            + ", ".join(failed_checks)
        )

    CACHE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_path = (
        CACHE_DIRECTORY
        / f"{partition_name}.npz"
    )

    np.savez(
        cache_path,
        text_tokens=packed_tokens,
        text_offsets=token_offset_array,
        trajectory_features=packed_trajectories,
        trajectory_offsets=trajectory_offset_array,
    )

    # Verify the serialized arrays without allowing pickle loading.
    with np.load(
        cache_path,
        allow_pickle=False,
    ) as cached_arrays:
        expected_arrays = {
            "text_tokens": packed_tokens,
            "text_offsets": token_offset_array,
            "trajectory_features": packed_trajectories,
            "trajectory_offsets": trajectory_offset_array,
        }

        serialization_matches = all(
            cached_arrays[name].dtype
            == expected_array.dtype
            and np.array_equal(
                cached_arrays[name],
                expected_array,
            )
            for name, expected_array
            in expected_arrays.items()
        )

    acceptance_checks[
        "cache_serialization_matches"
    ] = serialization_matches

    if not serialization_matches:
        raise ValueError(
            f"Cache serialization mismatch: {partition_name}"
        )

    return {
        "records": len(records),
        "text_tokens": len(packed_tokens),
        "trajectory_points": len(
            packed_trajectories
        ),
        "minimum_text_sequence_length": int(
            token_lengths.min()
        ),
        "maximum_text_sequence_length": int(
            token_lengths.max()
        ),
        "minimum_trajectory_length": int(
            trajectory_lengths.min()
        ),
        "maximum_trajectory_length": int(
            trajectory_lengths.max()
        ),
        "cache_size_bytes": (
            cache_path.stat().st_size
        ),
        "cache_sha256": (
            calculate_file_fingerprint(cache_path)
        ),
        "manifest_sha256": expected_fingerprint,
        "acceptance_checks": acceptance_checks,
    }


def main() -> None:
    """Generate model-ready caches for all primary partitions."""
    partition_report = load_json(
        PARTITION_REPORT_PATH
    )

    tokenizer_configuration = load_json(
        TOKENIZER_PATH
    )

    normalization_configuration = load_json(
        NORMALIZATION_PATH
    )

    partition_fingerprints = partition_report[
        "partition_manifest_sha256"
    ]

    training_fingerprint = (
        partition_fingerprints["training"]
    )

    for configuration in (
        tokenizer_configuration,
        normalization_configuration,
    ):
        if configuration[
            "fitted_partition"
        ] != "training":
            raise ValueError(
                "Configuration was not fitted on training data"
            )

        if configuration[
            "training_manifest_sha256"
        ] != training_fingerprint:
            raise ValueError(
                "Configuration training fingerprint mismatch"
            )

    tokenizer = CharacterTokenizer(
        characters=tuple(
            tokenizer_configuration["characters"]
        )
    )

    if dict(tokenizer.character_to_token) != (
        tokenizer_configuration["character_to_token"]
    ):
        raise ValueError(
            "Tokenizer configuration mapping mismatch"
        )

    normalization = NormalizationParameters(
        shared_scale=normalization_configuration[
            "shared_scale"
        ]
    )

    print("=== PREPARE MODEL-READY DATA ===")
    print("Vocabulary size:", tokenizer.vocabulary_size)
    print("Shared scale:", normalization.shared_scale)

    partition_results = {}

    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        for partition_name in (
            EXPECTED_PARTITION_COUNTS
        ):
            partition_results[partition_name] = (
                prepare_partition(
                    archive=archive,
                    partition_name=partition_name,
                    expected_fingerprint=(
                        partition_fingerprints[
                            partition_name
                        ]
                    ),
                    tokenizer=tokenizer,
                    normalization=normalization,
                )
            )

            print(
                f"{partition_name}: "
                f"{partition_results[partition_name]['records']:,}"
                " records prepared",
                flush=True,
            )

    summary = {
        "cache_format": "numpy_npz",
        "text_dtype": "int64",
        "trajectory_dtype": "float32",
        "trajectory_feature_count": 4,
        "vocabulary_size": tokenizer.vocabulary_size,
        "tokenizer_configuration_sha256": (
            calculate_file_fingerprint(
                TOKENIZER_PATH
            )
        ),
        "normalization_configuration_sha256": (
            calculate_file_fingerprint(
                NORMALIZATION_PATH
            )
        ),
        "total_records": sum(
            result["records"]
            for result in partition_results.values()
        ),
        "partitions": partition_results,
    }

    if summary["total_records"] != 27635:
        raise ValueError(
            "Prepared dataset record count mismatch"
        )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n=== PREPARATION SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\n=== ACCEPTANCE CHECKS ===")

    for partition_name, result in (
        partition_results.items()
    ):
        for check_name, passed in (
            result["acceptance_checks"].items()
        ):
            status = "PASS" if passed else "FAIL"

            print(
                f"{status}: "
                f"{partition_name}_{check_name}"
            )

    print("\nLocal caches:", CACHE_DIRECTORY)
    print("Aggregate report:", REPORT_PATH)


if __name__ == "__main__":
    main()
