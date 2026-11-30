
"""Prepare character-local training and validation datasets."""

import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from handwriting_studio.character_trajectory_preprocessing import (
    CHARACTER_POINT_COUNT,
    SUPPORTED_CHARACTERS,
    extract_character_strokes,
    prepare_character_trajectory,
)
from handwriting_studio.dataset_decoder import (
    decode_handwriting_record,
)
from handwriting_studio.handwriting_dataset import (
    calculate_file_fingerprint,
)


DATASET_PATH = Path("data/raw/refined_BRUSH.zip")

PARTITION_DIRECTORY = Path(
    "data/processed/partitions"
)

OUTPUT_DIRECTORY = Path(
    "data/processed/character_local"
)

REPORT_PATH = Path(
    "reports/character_local_data/summary.json"
)

CHARACTER_TO_INDEX = {
    character: index
    for index, character in enumerate(
        SUPPORTED_CHARACTERS
    )
}


def prepare_partition(
    archive: ZipFile,
    partition: str,
) -> dict:
    """Extract and normalize individual character samples."""
    manifest_path = (
        PARTITION_DIRECTORY / f"{partition}.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    trajectories = []
    character_labels = []
    writer_ids = []

    character_counts: Counter[str] = Counter()
    excluded: Counter[str] = Counter()

    for record_index, metadata in enumerate(
        manifest,
        start=1,
    ):
        record = decode_handwriting_record(
            archive.read(metadata["record_name"])
        )

        alignment_indices = (
            record.alignment.argmax(axis=1)
        )

        for character_index, character in enumerate(
            record.text
        ):
            if character not in CHARACTER_TO_INDEX:
                excluded["unsupported_character"] += 1
                continue

            strokes = extract_character_strokes(
                record.drawing,
                alignment_indices,
                character_index,
            )

            if not strokes:
                excluded["missing_trajectory"] += 1
                continue

            if sum(map(len, strokes)) < 2:
                excluded["insufficient_points"] += 1
                continue

            coordinates = np.concatenate(
                strokes,
                axis=0,
            )

            if not np.isfinite(coordinates).all():
                raise ValueError(
                    "Nonfinite source coordinates"
                )

            if np.ptp(coordinates, axis=0).max() <= 0:
                excluded["zero_spatial_extent"] += 1
                continue

            minimum_point_budget = sum(
                1 if len(stroke) == 1 else 2
                for stroke in strokes
            )

            if minimum_point_budget > CHARACTER_POINT_COUNT:
                excluded["excessive_stroke_count"] += 1
                continue

            trajectory = prepare_character_trajectory(
                strokes
            )

            trajectories.append(trajectory)

            character_labels.append(
                CHARACTER_TO_INDEX[character]
            )

            writer_ids.append(
                metadata["writer_id"]
            )

            character_counts[character] += 1

        if record_index % 5000 == 0:
            print(
                f"{partition}: "
                f"{record_index:,}/{len(manifest):,} records | "
                f"{len(trajectories):,} characters",
                flush=True,
            )

    trajectory_array = np.stack(
        trajectories
    ).astype(np.float32)

    label_array = np.asarray(
        character_labels,
        dtype=np.int64,
    )

    writer_array = np.asarray(
        writer_ids,
        dtype=np.int64,
    )

    assert trajectory_array.shape == (
        len(label_array),
        CHARACTER_POINT_COUNT,
        3,
    )

    assert len(writer_array) == len(label_array)

    assert np.isfinite(trajectory_array).all()

    assert np.abs(
        trajectory_array[:, :, :2]
    ).max() <= 1.000001

    assert np.isin(
        trajectory_array[:, :, 2],
        [0, 1],
    ).all()

    assert np.all(
        trajectory_array[:, -1, 2] == 1
    )

    destination = (
        OUTPUT_DIRECTORY / f"{partition}.npz"
    )

    np.savez(
        destination,
        trajectories=trajectory_array,
        character_labels=label_array,
        writer_ids=writer_array,
    )

    return {
        "source_records": len(manifest),
        "character_samples": len(label_array),
        "writer_count": len(np.unique(writer_array)),
        "writer_ids": np.unique(writer_array).tolist(),
        "trajectory_shape": list(
            trajectory_array.shape
        ),
        "character_counts": {
            character: character_counts[character]
            for character in SUPPORTED_CHARACTERS
        },
        "missing_characters": [
            character
            for character in SUPPORTED_CHARACTERS
            if character_counts[character] == 0
        ],
        "minimum_samples_per_character": min(
            character_counts.get(character, 0)
            for character in SUPPORTED_CHARACTERS
        ),
        "maximum_samples_per_character": max(
            character_counts.values()
        ),
        "mean_stroke_count": float(
            trajectory_array[:, :, 2]
            .sum(axis=1)
            .mean()
        ),
        "excluded_character_occurrences": dict(
            excluded
        ),
        "manifest_sha256": calculate_file_fingerprint(
            manifest_path
        ),
        "cache_size_bytes": destination.stat().st_size,
        "cache_sha256": calculate_file_fingerprint(
            destination
        ),
    }


def main() -> None:
    """Prepare character datasets without accessing test records."""
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    partitions = {}

    with ZipFile(DATASET_PATH) as archive:
        for partition in ("training", "validation"):
            partitions[partition] = prepare_partition(
                archive,
                partition,
            )

    training_writers = set(
        partitions["training"]["writer_ids"]
    )

    validation_writers = set(
        partitions["validation"]["writer_ids"]
    )

    assert not (
        training_writers & validation_writers
    )

    assert not partitions["training"][
        "missing_characters"
    ]

    summary = {
        "representation": (
            "fixed_length_local_character_trajectory"
        ),
        "number_of_character_classes": len(
            SUPPORTED_CHARACTERS
        ),
        "supported_characters": SUPPORTED_CHARACTERS,
        "character_to_index": CHARACTER_TO_INDEX,
        "points_per_character": CHARACTER_POINT_COUNT,
        "trajectory_features": [
            "x",
            "y",
            "stroke_end",
        ],
        "coordinate_normalization": (
            "centered_uniform_extent_scaling"
        ),
        "resampling_method": (
            "stroke_wise_arc_length_interpolation"
        ),
        "writer_disjoint": True,
        "partitions": partitions,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n=== CHARACTER-LOCAL DATA PREPARATION ===")

    print(json.dumps(summary, indent=2))

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()
