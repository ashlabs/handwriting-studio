
"""Preview individual character trajectories extracted from BRUSH.

Use training records only. Preserve stroke boundaries and avoid
connecting trajectory points that were separated in the source.
"""

import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

from handwriting_studio.dataset_decoder import (
    decode_handwriting_record,
)


DATASET_PATH = Path("data/raw/refined_BRUSH.zip")

MANIFEST_PATH = Path(
    "data/processed/partitions/training.json"
)

OUTPUT_DIRECTORY = Path(
    "outputs/character_extraction_preview"
)

CHARACTERS = "AaBbGgHhIiJjMmOoTtWw0123456789"

SAMPLES_PER_CHARACTER = 8

RANDOM_SEED = 42


def extract_character_strokes(
    drawing: np.ndarray,
    alignment_indices: np.ndarray,
    character_index: int,
) -> list[np.ndarray]:
    """Extract contiguous strokes belonging to one character.

    Each returned array contains absolute coordinates with
    shape (number_of_points, 2).
    """
    selected_indices = np.flatnonzero(
        alignment_indices == character_index
    )

    if len(selected_indices) == 0:
        return []

    strokes = []
    current_stroke = []

    previous_index = None

    for point_index in selected_indices:
        if previous_index is not None:
            discontinuous = (
                point_index != previous_index + 1
            )

            previous_stroke_ended = (
                drawing[previous_index, 2] == 1
            )

            if discontinuous or previous_stroke_ended:
                if current_stroke:
                    strokes.append(
                        np.asarray(current_stroke)
                    )

                current_stroke = []

        current_stroke.append(
            drawing[point_index, :2]
        )

        previous_index = point_index

    if current_stroke:
        strokes.append(
            np.asarray(current_stroke)
        )

    return strokes


def main() -> None:
    """Extract and visualize representative training characters."""
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    random_generator = np.random.default_rng(
        RANDOM_SEED
    )

    record_order = random_generator.permutation(
        len(manifest)
    )

    samples = defaultdict(list)

    with ZipFile(DATASET_PATH) as archive:
        for sample_index in record_order:
            metadata = manifest[int(sample_index)]

            record = decode_handwriting_record(
                archive.read(metadata["record_name"])
            )

            alignment_indices = (
                record.alignment.argmax(axis=1)
            )

            for character_index, character in enumerate(
                record.text
            ):
                if character not in CHARACTERS:
                    continue

                if (
                    len(samples[character])
                    >= SAMPLES_PER_CHARACTER
                ):
                    continue

                # Use at most one sample per writer for
                # each character in this visual preview.
                if any(
                    sample["writer_id"] == metadata["writer_id"]
                    for sample in samples[character]
                ):
                    continue

                strokes = extract_character_strokes(
                    record.drawing,
                    alignment_indices,
                    character_index,
                )

                if not strokes:
                    continue

                point_count = sum(
                    len(stroke)
                    for stroke in strokes
                )

                samples[character].append({
                    "writer_id": metadata["writer_id"],
                    "strokes": strokes,
                    "point_count": point_count,
                })

            if all(
                len(samples[character])
                >= SAMPLES_PER_CHARACTER
                for character in CHARACTERS
            ):
                break

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Split the contact sheets into smaller groups
    # for convenient visual inspection.
    characters_per_sheet = 10

    for sheet_index, start in enumerate(
        range(
            0,
            len(CHARACTERS),
            characters_per_sheet,
        ),
        start=1,
    ):
        selected_characters = CHARACTERS[
            start:start + characters_per_sheet
        ]

        figure, axes = plt.subplots(
            len(selected_characters),
            SAMPLES_PER_CHARACTER,
            figsize=(
                2 * SAMPLES_PER_CHARACTER,
                1.8 * len(selected_characters),
            ),
            squeeze=False,
        )

        for row, character in enumerate(
            selected_characters
        ):
            for column in range(SAMPLES_PER_CHARACTER):
                axis = axes[row, column]
                axis.axis("off")

                if column >= len(samples[character]):
                    axis.set_title("Unavailable")
                    continue

                sample = samples[character][column]

                for stroke in sample["strokes"]:
                    if len(stroke) == 1:
                        axis.plot(
                            stroke[:, 0],
                            stroke[:, 1],
                            ".",
                            color="navy",
                            markersize=3,
                        )
                    else:
                        axis.plot(
                            stroke[:, 0],
                            stroke[:, 1],
                            color="navy",
                            linewidth=1.5,
                        )

                axis.set_aspect(
                    "equal",
                    adjustable="box",
                )

                axis.invert_yaxis()

                axis.set_title(
                    f"{character!r} | "
                    f"{sample['point_count']} points",
                    fontsize=9,
                )

        figure.tight_layout()

        destination = (
            OUTPUT_DIRECTORY
            / f"comparison_{sheet_index:02d}.png"
        )

        figure.savefig(
            destination,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(figure)

        print("Created:", destination)

    print("\n=== CHARACTER EXTRACTION PREVIEW ===")

    for character in CHARACTERS:
        print(
            f"{character!r}: "
            f"{len(samples[character])} samples"
        )

    print(
        "\nTotal extracted characters:",
        sum(
            len(character_samples)
            for character_samples in samples.values()
        ),
    )


if __name__ == "__main__":
    main()
