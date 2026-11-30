
"""Prepare character alignment targets for handwriting generation.

The existing model-ready dataset remains unchanged. Companion NumPy
archives contain alignment targets and original partition sample indices.

Only monotonic records with no whitespace-aligned trajectory points
are retained for the forward-only generation model.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from handwriting_studio.dataset_decoder import (
    decode_handwriting_record,
)
from handwriting_studio.dataset_validator import (
    validate_handwriting_record,
)
from handwriting_studio.handwriting_dataset import (
    calculate_file_fingerprint,
)


ARCHIVE_PATH = Path("data/raw/refined_BRUSH.zip")

PARTITION_DIRECTORY = Path(
    "data/processed/partitions"
)

BASELINE_CACHE_DIRECTORY = Path(
    "data/processed/model_ready"
)

ALIGNMENT_CACHE_DIRECTORY = Path(
    "data/processed/alignment_ready"
)

BASELINE_REPORT_PATH = Path(
    "reports/training_data_preparation/summary.json"
)

REPORT_PATH = Path(
    "reports/alignment_data_preparation/summary.json"
)

PARTITIONS = ("training", "validation")


def prepare_partition(
    archive: ZipFile,
    partition: str,
    baseline_metadata: dict,
) -> dict:
    """Prepare packed alignment targets for one dataset partition."""
    manifest_path = (
        PARTITION_DIRECTORY / f"{partition}.json"
    )

    baseline_cache_path = (
        BASELINE_CACHE_DIRECTORY / f"{partition}.npz"
    )

    manifest_fingerprint = calculate_file_fingerprint(
        manifest_path
    )

    baseline_cache_fingerprint = (
        calculate_file_fingerprint(baseline_cache_path)
    )

    if (
        manifest_fingerprint
        != baseline_metadata["manifest_sha256"]
    ):
        raise ValueError("Manifest fingerprint mismatch")

    if (
        baseline_cache_fingerprint
        != baseline_metadata["cache_sha256"]
    ):
        raise ValueError("Baseline cache fingerprint mismatch")

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    with np.load(
        baseline_cache_path,
        allow_pickle=False,
    ) as baseline_cache:
        baseline_trajectory_lengths = np.diff(
            baseline_cache["trajectory_offsets"]
        )

    if not (
        len(manifest)
        == len(baseline_trajectory_lengths)
        == baseline_metadata["records"]
    ):
        raise ValueError("Baseline record count mismatch")

    retained_indices: list[int] = []
    position_sequences: list[np.ndarray] = []
    completion_sequences: list[np.ndarray] = []

    trajectory_offsets = [0]

    excluded: Counter[str] = Counter()
    retained_characters: Counter[str] = Counter()

    for sample_index, metadata in enumerate(manifest):
        record = decode_handwriting_record(
            archive.read(metadata["record_name"])
        )

        validation = validate_handwriting_record(record)

        if not validation.is_valid:
            raise ValueError(
                f"Invalid eligible record: "
                f"{metadata['record_name']}"
            )

        if record.text != metadata["text"]:
            raise ValueError("Record text mismatch")

        if len(record.drawing) != (
            baseline_trajectory_lengths[sample_index]
        ):
            raise ValueError("Trajectory length mismatch")

        trajectory_fingerprint = hashlib.sha256(
            record.drawing.tobytes()
        ).hexdigest()

        if trajectory_fingerprint != (
            metadata["trajectory_sha256"]
        ):
            raise ValueError("Trajectory fingerprint mismatch")

        # Extract character positions from one-hot alignment rows.
        character_indices = (
            record.alignment.argmax(axis=1)
            .astype(np.int64)
        )

        if np.any(np.diff(character_indices) < 0):
            excluded["nonmonotonic_alignment"] += 1
            continue

        drawable_indices = np.asarray(
            [
                index
                for index, character in enumerate(record.text)
                if not character.isspace()
            ],
            dtype=np.int64,
        )

        # Exclude rare records containing whitespace-aligned
        # trajectory points. No trajectory points are removed.
        if any(
            record.text[index].isspace()
            for index in np.unique(character_indices)
        ):
            excluded["aligned_whitespace"] += 1
            continue

        # Every drawable character must be visited in order.
        if not np.array_equal(
            np.unique(character_indices),
            drawable_indices,
        ):
            raise ValueError(
                "Drawable character coverage mismatch"
            )

        # Offset character indices to account for the BOS token.
        encoder_positions = character_indices + 1

        # A character is complete when the following point
        # belongs to another character, or the sequence ends.
        completion_targets = np.zeros(
            len(character_indices),
            dtype=np.float32,
        )

        completion_targets[:-1] = (
            character_indices[1:]
            != character_indices[:-1]
        )

        completion_targets[-1] = 1.0

        if int(completion_targets.sum()) != len(
            drawable_indices
        ):
            raise ValueError(
                "Character completion target mismatch"
            )

        retained_indices.append(sample_index)

        position_sequences.append(encoder_positions)
        completion_sequences.append(completion_targets)

        trajectory_offsets.append(
            trajectory_offsets[-1]
            + len(character_indices)
        )

        retained_characters.update(record.text)

        if (sample_index + 1) % 5000 == 0:
            print(
                f"{partition}: "
                f"{sample_index + 1:,}/{len(manifest):,}",
                flush=True,
            )

    sample_indices = np.asarray(
        retained_indices,
        dtype=np.int64,
    )

    if len(sample_indices) == 0:
        raise ValueError("No eligible alignment records")

    character_positions = np.concatenate(
        position_sequences
    )

    character_completion_targets = np.concatenate(
        completion_sequences
    )

    offsets = np.asarray(
        trajectory_offsets,
        dtype=np.int64,
    )

    assert (
        len(retained_indices)
        + sum(excluded.values())
        == len(manifest)
    )

    assert (
        offsets[-1]
        == len(character_positions)
        == len(character_completion_targets)
    )

    assert np.array_equal(
        np.diff(offsets),
        baseline_trajectory_lengths[sample_indices],
    )

    assert np.all(character_positions >= 1)

    assert np.all(
        character_completion_targets[offsets[1:] - 1]
        == 1
    )

    ALIGNMENT_CACHE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_path = (
        ALIGNMENT_CACHE_DIRECTORY / f"{partition}.npz"
    )

    np.savez(
        cache_path,
        sample_indices=sample_indices,
        character_positions=character_positions,
        character_completion_targets=(
            character_completion_targets
        ),
        trajectory_offsets=offsets,
    )

    number_of_points = len(character_positions)

    number_of_completions = int(
        character_completion_targets.sum()
    )

    return {
        "original_records": len(manifest),
        "retained_records": len(sample_indices),
        "retention_percentage": (
            100 * len(sample_indices) / len(manifest)
        ),
        "excluded_records": dict(excluded),
        "trajectory_points": number_of_points,
        "character_completions": number_of_completions,
        "mean_points_per_character": (
            number_of_points / number_of_completions
        ),
        "character_completion_positive_rate": (
            number_of_completions / number_of_points
        ),
        "retained_characters": sorted(
            retained_characters
        ),
        "cache_size_bytes": cache_path.stat().st_size,
        "cache_sha256": calculate_file_fingerprint(
            cache_path
        ),
        "baseline_cache_sha256": (
            baseline_cache_fingerprint
        ),
        "manifest_sha256": manifest_fingerprint,
    }


def main() -> None:
    """Prepare alignment caches for training and validation."""
    baseline_report = json.loads(
        BASELINE_REPORT_PATH.read_text(
            encoding="utf-8"
        )
    )

    results = {}

    with ZipFile(ARCHIVE_PATH) as archive:
        for partition in PARTITIONS:
            results[partition] = prepare_partition(
                archive=archive,
                partition=partition,
                baseline_metadata=(
                    baseline_report["partitions"][partition]
                ),
            )

    original_training_characters = set(
        json.loads(
            Path("configs/tokenizer.json").read_text(
                encoding="utf-8"
            )
        )["characters"]
    )

    retained_training_characters = set(
        results["training"]["retained_characters"]
    )

    missing_training_characters = sorted(
        original_training_characters
        - retained_training_characters
    )

    summary = {
        "alignment_policy": "forward_only",
        "character_position_offset": 1,
        "whitespace_policy": (
            "retain_text_skip_trajectory_progression"
        ),
        "baseline_report_sha256": (
            calculate_file_fingerprint(BASELINE_REPORT_PATH)
        ),
        "partitions": results,
        "missing_training_characters": (
            missing_training_characters
        ),
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(summary, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )

    print("\n=== ALIGNMENT DATA PREPARATION ===")
    print(json.dumps(summary, indent=2))

    print("\nAlignment caches:", ALIGNMENT_CACHE_DIRECTORY)
    print("Report:", REPORT_PATH)

    if missing_training_characters:
        raise ValueError(
            "Character coverage lost during alignment filtering"
        )


if __name__ == "__main__":
    main()
