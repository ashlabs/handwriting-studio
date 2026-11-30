
"""Audit character progression in the BRUSH training partition."""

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


DATASET_PATH = Path(
    "data/raw/refined_BRUSH.zip"
)

MANIFEST_PATH = Path(
    "data/processed/partitions/training.json"
)

REPORT_PATH = Path(
    "reports/character_alignment/summary.json"
)


def summarize_values(
    values: list[int],
) -> dict[str, int | float]:
    """Summarize observed character durations."""
    if not values:
        return {}

    array = np.asarray(values)

    return {
        "count": len(values),
        "minimum": int(array.min()),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "maximum": int(array.max()),
    }


def main() -> None:
    """Measure character alignment and progression characteristics."""
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    counts: Counter[str] = Counter()

    character_durations: list[int] = []
    whitespace_durations: list[int] = []

    backward_jump_sizes: list[int] = []

    backward_transition_characters: Counter[str] = Counter()

    nonmonotonic_examples: list[dict] = []

    with ZipFile(DATASET_PATH) as archive:
        for record_index, metadata in enumerate(
            manifest,
            start=1,
        ):
            record = decode_handwriting_record(
                archive.read(metadata["record_name"])
            )

            validation = validate_handwriting_record(record)

            if not validation.is_valid:
                raise ValueError(
                    f"Invalid eligible record: "
                    f"{metadata['record_name']}: "
                    f"{validation.issues}"
                )

            assert record.text == metadata["text"]

            character_indices = (
                record.alignment.argmax(axis=1)
            )

            assert len(character_indices) == (
                metadata["number_of_points"]
            )

            transitions = np.diff(character_indices)

            backward_positions = np.flatnonzero(
                transitions < 0
            )

            counts["records"] += 1

            counts["trajectory_points"] += len(
                character_indices
            )

            counts["trajectory_transitions"] += len(
                transitions
            )

            counts["same_character_transitions"] += int(
                np.count_nonzero(transitions == 0)
            )

            counts["forward_transitions"] += int(
                np.count_nonzero(transitions > 0)
            )

            counts["backward_transitions"] += len(
                backward_positions
            )

            counts["forward_jumps_larger_than_one"] += int(
                np.count_nonzero(transitions > 1)
            )

            if len(backward_positions) == 0:
                counts["monotonic_records"] += 1
            else:
                counts["nonmonotonic_records"] += 1

                backward_jump_sizes.extend(
                    (-transitions[backward_positions])
                    .astype(int)
                    .tolist()
                )

                for position in backward_positions:
                    destination_index = int(
                        character_indices[position + 1]
                    )

                    backward_transition_characters[
                        record.text[destination_index]
                    ] += 1

                if len(nonmonotonic_examples) < 10:
                    progression = character_indices[
                        np.concatenate((
                            [True],
                            transitions != 0,
                        ))
                    ]

                    nonmonotonic_examples.append({
                        "text": record.text,
                        "character_progression": (
                            progression.tolist()
                        ),
                        "backward_transitions": int(
                            len(backward_positions)
                        ),
                    })

            character_point_counts = (
                record.alignment.sum(axis=0)
                .astype(np.int64)
            )

            for character, point_count in zip(
                record.text,
                character_point_counts,
            ):
                if character.isspace():
                    counts["whitespace_characters"] += 1

                    whitespace_durations.append(
                        int(point_count)
                    )

                    if point_count > 0:
                        counts[
                            "aligned_whitespace_characters"
                        ] += 1
                else:
                    counts["nonspace_characters"] += 1

                    character_durations.append(
                        int(point_count)
                    )

            if record_index % 5000 == 0:
                print(
                    f"Processed {record_index:,} records",
                    flush=True,
                )

    assert counts["records"] == len(manifest)

    assert (
        counts["monotonic_records"]
        + counts["nonmonotonic_records"]
        == counts["records"]
    )

    assert (
        counts["same_character_transitions"]
        + counts["forward_transitions"]
        + counts["backward_transitions"]
        == counts["trajectory_transitions"]
    )

    character_changes = (
        counts["forward_transitions"]
        + counts["backward_transitions"]
    )

    summary = {
        "partition": "training",
        "counts": dict(counts),
        "monotonic_record_percentage": (
            100 * counts["monotonic_records"]
            / counts["records"]
        ),
        "backward_transition_percentage": (
            100 * counts["backward_transitions"]
            / counts["trajectory_transitions"]
        ),
        "backward_character_change_percentage": (
            100 * counts["backward_transitions"]
            / max(character_changes, 1)
        ),
        "aligned_whitespace_percentage": (
            100 * counts["aligned_whitespace_characters"]
            / max(counts["whitespace_characters"], 1)
        ),
        "nonspace_character_durations": summarize_values(
            character_durations
        ),
        "whitespace_character_durations": summarize_values(
            whitespace_durations
        ),
        "backward_jump_sizes": summarize_values(
            backward_jump_sizes
        ),
        "common_backward_transition_destinations": dict(
            backward_transition_characters.most_common(15)
        ),
        "nonmonotonic_examples": nonmonotonic_examples,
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

    print("\n=== CHARACTER ALIGNMENT AUDIT ===")
    print(json.dumps(summary, indent=2, allow_nan=False))

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()
