
"""Evaluate the frozen AI Handwriting Studio release.

Generate automated quality metrics and randomized human-review
artifacts without modifying trained model parameters.
"""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from handwriting_studio.character_vae_inference import (
    CharacterGenerationConfiguration,
    CharacterVAEGenerator,
)
from handwriting_studio.handwriting_composition import (
    CompositionConfiguration,
    compose_handwriting,
)
from handwriting_studio.handwriting_renderer import (
    render_png,
    render_svg,
)
from handwriting_studio.rendering_configuration import (
    RenderingConfiguration,
)
from handwriting_studio.handwriting_dataset import (
    calculate_file_fingerprint,
)


RELEASE_PATH = Path(
    "configs/character_vae_release.json"
)

PROMPTS_PATH = Path(
    "configs/final_evaluation_prompts.json"
)

FINGERPRINT_PATH = Path(
    "reports/final_evaluation/artifact_sha256.txt"
)

REPORT_DIRECTORY = Path(
    "reports/final_evaluation"
)

OUTPUT_DIRECTORY = Path(
    "outputs/final_evaluation"
)

TRAINING_CACHE = Path(
    "data/processed/character_local/training.npz"
)

DATA_REPORT_PATH = Path(
    "reports/character_local_data/summary.json"
)


def load_json(path: Path) -> dict:
    """Load a structured JSON document."""
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path: Path, content) -> None:
    """Save a structured evaluation artifact."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            content,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def verify_release_artifacts() -> None:
    """Verify fingerprints of the frozen release artifacts."""
    verified = set()

    for line in FINGERPRINT_PATH.read_text(
        encoding="utf-8"
    ).splitlines():
        fingerprint, filename = line.split(maxsplit=1)

        path = Path(filename.strip())

        if calculate_file_fingerprint(path) != fingerprint:
            raise ValueError(
                f"Release artifact changed: {path}"
            )

        verified.add(path)

        print("Fingerprint verified:", path)

    release = load_json(RELEASE_PATH)

    expected = {
        RELEASE_PATH,
        Path(release["checkpoint_path"]),
        Path(release["latent_statistics_path"]),
    }

    if verified != expected:
        raise ValueError(
            "Unexpected release fingerprint manifest"
        )


def verify_unseen_prompts(
    prompts: list[str],
) -> dict:
    """Check whether complete prompts occur in source manifests."""
    source_texts = set()

    for partition in ("training", "validation"):
        manifest = json.loads(
            Path(
                f"data/processed/partitions/{partition}.json"
            ).read_text(encoding="utf-8")
        )

        source_texts.update(
            " ".join(record["text"].casefold().split())
            for record in manifest
        )

    matches = [
        prompt
        for prompt in prompts
        if " ".join(prompt.casefold().split())
        in source_texts
    ]

    if matches:
        raise ValueError(
            f"Evaluation prompts overlap source text: {matches}"
        )

    return {
        "prompt_count": len(prompts),
        "distinct_source_texts": len(source_texts),
        "exact_text_matches": matches,
        "all_prompts_unseen": not matches,
    }


def trajectory_fingerprint(
    coordinates: np.ndarray,
    stroke_endings: np.ndarray,
) -> str:
    """Fingerprint a trajectory in the training representation."""
    trajectory = np.column_stack(
        (
            coordinates,
            stroke_endings,
        )
    ).astype(np.float32)

    return hashlib.sha256(
        trajectory.tobytes(order="C")
    ).hexdigest()


def load_training_fingerprints() -> list[set[str]]:
    """Fingerprint normalized training trajectories by character."""
    report = load_json(DATA_REPORT_PATH)

    expected_fingerprint = report[
        "partitions"
    ]["training"]["cache_sha256"]

    if calculate_file_fingerprint(
        TRAINING_CACHE
    ) != expected_fingerprint:
        raise ValueError(
            "Training cache fingerprint mismatch"
        )

    with np.load(
        TRAINING_CACHE,
        allow_pickle=False,
    ) as cache:
        trajectories = cache["trajectories"]
        labels = cache["character_labels"]

    fingerprints = [
        set() for _ in range(62)
    ]

    for trajectory, label in zip(
        trajectories,
        labels,
    ):
        fingerprint = trajectory_fingerprint(
            trajectory[:, :2],
            trajectory[:, 2],
        )

        fingerprints[int(label)].add(fingerprint)

    print(
        "Training trajectories fingerprinted:",
        len(trajectories),
    )

    return fingerprints


def validate_character(character) -> None:
    """Validate a generated local trajectory."""
    assert character.coordinates.shape == (48, 2)

    assert character.stroke_endings.shape == (48,)

    assert character.stroke_endings.dtype == np.bool_

    assert np.isfinite(
        character.coordinates
    ).all()

    assert (
        np.abs(character.coordinates).max()
        <= 1.000001
    )

    assert character.stroke_endings[-1]

    assert np.ptp(
        character.coordinates,
        axis=0,
    ).max() > 0


def compare_training_trajectory(
    character,
    supported_characters: str,
    fingerprints: list[set[str]],
) -> bool:
    """Check for exact reproduction of a training trajectory."""
    label = supported_characters.index(
        character.character
    )

    fingerprint = trajectory_fingerprint(
        character.coordinates,
        character.stroke_endings,
    )

    return fingerprint in fingerprints[label]


def create_generation_configuration(
    release: dict,
    seed: int,
) -> CharacterGenerationConfiguration:
    """Create generation settings with a controlled seed."""
    settings = dict(release["generation"])
    settings["random_seed"] = seed

    return CharacterGenerationConfiguration(
        **settings
    )


def evaluate_characters(
    generator: CharacterVAEGenerator,
    release: dict,
    evaluation: dict,
    fingerprints: list[set[str]],
) -> tuple[list[dict], list[dict]]:
    """Generate individual characters for blind recognition."""
    supported = release["supported_characters"]

    records = []
    review_samples = []

    for seed in evaluation[
        "character_evaluation_seeds"
    ]:
        configuration = (
            create_generation_configuration(
                release,
                seed,
            )
        )

        characters = generator.generate(
            supported,
            configuration,
        )

        for character in characters:
            validate_character(character)

            exact_match = compare_training_trajectory(
                character,
                supported,
                fingerprints,
            )

            records.append({
                "character": character.character,
                "seed": seed,
                "point_count": len(
                    character.coordinates
                ),
                "stroke_count": int(
                    character.stroke_endings.sum()
                ),
                "exact_training_match": exact_match,
            })

            review_samples.append({
                "expected_text": character.character,
                "coordinates": character.coordinates,
                "stroke_endings": character.stroke_endings,
                "seed": seed,
            })

    return records, review_samples


def evaluate_text(
    generator: CharacterVAEGenerator,
    release: dict,
    evaluation: dict,
    fingerprints: list[set[str]],
) -> tuple[list[dict], list[dict]]:
    """Generate unseen phrases and validate exported artifacts."""
    supported = release["supported_characters"]

    composition = CompositionConfiguration(
        **release["composition"]
    )

    rendering = RenderingConfiguration(
        **release["rendering"]
    )

    records = []
    review_samples = []

    for prompt in evaluation["text_prompts"]:
        for seed in evaluation[
            "text_evaluation_seeds"
        ]:
            configuration = (
                create_generation_configuration(
                    release,
                    seed,
                )
            )

            start_time = time.perf_counter()

            characters = generator.generate(
                prompt,
                configuration,
            )

            handwriting = compose_handwriting(
                prompt,
                characters,
                composition,
            )

            generation_seconds = (
                time.perf_counter() - start_time
            )

            expected_characters = [
                character
                for character in prompt
                if character != " "
            ]

            assert [
                character.character
                for character in characters
            ] == expected_characters

            assert handwriting.number_of_points == (
                len(expected_characters) * 48
            )

            assert np.isfinite(
                handwriting.coordinates
            ).all()

            assert handwriting.completed

            exact_matches = 0

            for character in characters:
                validate_character(character)

                exact_matches += int(
                    compare_training_trajectory(
                        character,
                        supported,
                        fingerprints,
                    )
                )

            sample_id = (
                f"text_{len(records) + 1:03d}"
            )

            destination = (
                OUTPUT_DIRECTORY
                / "generated_text"
                / sample_id
            )

            destination.mkdir(
                parents=True,
                exist_ok=True,
            )

            png_path = (
                destination / "handwriting.png"
            )

            svg_path = (
                destination / "handwriting.svg"
            )

            png_content = render_png(
                handwriting,
                rendering,
            )

            svg_content = render_svg(
                handwriting,
                rendering,
            )

            assert png_content.startswith(
                b"\x89PNG\r\n\x1a\n"
            )

            assert (
                "AI-generated handwriting"
                in svg_content
            )

            png_path.write_bytes(png_content)

            svg_path.write_text(
                svg_content,
                encoding="utf-8",
            )

            records.append({
                "sample_id": sample_id,
                "text": prompt,
                "seed": seed,
                "character_count": len(characters),
                "point_count": handwriting.number_of_points,
                "stroke_count": handwriting.number_of_strokes,
                "generation_seconds": generation_seconds,
                "exact_training_matches": exact_matches,
                "png_export": True,
                "svg_export": True,
            })

            review_samples.append({
                "expected_text": prompt,
                "seed": seed,
                "image_path": png_path,
            })

    return records, review_samples


def evaluate_reproducibility(
    generator: CharacterVAEGenerator,
    release: dict,
    prompts: list[str],
) -> list[dict]:
    """Measure repeated generation and different-seed variation."""
    records = []

    composition = CompositionConfiguration(
        **release["composition"]
    )

    for prompt in prompts[:10]:
        first_configuration = (
            create_generation_configuration(
                release,
                104729,
            )
        )

        second_configuration = (
            create_generation_configuration(
                release,
                130363,
            )
        )

        first = compose_handwriting(
            prompt,
            generator.generate(
                prompt,
                first_configuration,
            ),
            composition,
        )

        repeated = compose_handwriting(
            prompt,
            generator.generate(
                prompt,
                first_configuration,
            ),
            composition,
        )

        different = compose_handwriting(
            prompt,
            generator.generate(
                prompt,
                second_configuration,
            ),
            composition,
        )

        same_seed_equal = (
            np.array_equal(
                first.coordinates,
                repeated.coordinates,
            )
            and np.array_equal(
                first.stroke_endings,
                repeated.stroke_endings,
            )
        )

        different_seed_distinct = not (
            np.array_equal(
                first.coordinates,
                different.coordinates,
            )
            and np.array_equal(
                first.stroke_endings,
                different.stroke_endings,
            )
        )

        records.append({
            "text": prompt,
            "same_seed_exact_match": same_seed_equal,
            "different_seed_distinct": different_seed_distinct,
        })

    return records


def create_character_review(
    samples: list[dict],
    random_seed: int,
) -> list[dict]:
    """Create randomized character sheets without expected labels."""
    destination = (
        OUTPUT_DIRECTORY / "blind_character_review"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    random_generator = np.random.default_rng(
        random_seed
    )

    order = random_generator.permutation(
        len(samples)
    )

    answer_key = []

    samples_per_page = 40

    for page, start in enumerate(
        range(0, len(samples), samples_per_page),
        start=1,
    ):
        figure, axes = plt.subplots(
            8,
            5,
            figsize=(9, 12),
        )

        for axis in axes.flat:
            axis.axis("off")

        selected = order[
            start:start + samples_per_page
        ]

        for index, sample_index in enumerate(selected):
            sample = samples[int(sample_index)]

            review_id = (
                f"C{start + index + 1:03d}"
            )

            axis = axes.flat[index]

            coordinates = sample["coordinates"]
            stroke_endings = sample["stroke_endings"]

            stroke_start = 0

            for end in np.flatnonzero(
                stroke_endings
            ):
                stroke = coordinates[
                    stroke_start:end + 1
                ]

                axis.plot(
                    stroke[:, 0],
                    stroke[:, 1],
                    color="navy",
                    linewidth=1.7,
                    marker="."
                    if len(stroke) == 1
                    else None,
                )

                stroke_start = end + 1

            axis.set_xlim(-1.15, 1.15)
            axis.set_ylim(1.15, -1.15)
            axis.set_aspect("equal")

            axis.set_title(
                review_id,
                fontsize=10,
            )

            answer_key.append({
                "review_id": review_id,
                "expected_text": sample["expected_text"],
                "seed": sample["seed"],
            })

        figure.tight_layout()

        figure.savefig(
            destination
            / f"review_{page:02d}.png",
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(figure)

    return answer_key


def create_text_review(
    samples: list[dict],
    random_seed: int,
) -> list[dict]:
    """Create randomized text samples without reference labels."""
    destination = (
        OUTPUT_DIRECTORY / "blind_text_review"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    random_generator = np.random.default_rng(
        random_seed
    )

    order = random_generator.permutation(
        len(samples)
    )

    answer_key = []

    for index, sample_index in enumerate(
        order,
        start=1,
    ):
        sample = samples[int(sample_index)]

        review_id = f"T{index:03d}"

        (
            destination / f"{review_id}.png"
        ).write_bytes(
            sample["image_path"].read_bytes()
        )

        answer_key.append({
            "review_id": review_id,
            "expected_text": sample["expected_text"],
            "seed": sample["seed"],
        })

    return answer_key


def main() -> None:
    """Execute the frozen release evaluation."""
    print("=== FINAL RELEASE EVALUATION ===")

    release = load_json(RELEASE_PATH)
    evaluation = load_json(PROMPTS_PATH)

    verify_release_artifacts()

    unseen = verify_unseen_prompts(
        evaluation["text_prompts"]
    )

    generator = CharacterVAEGenerator(
        checkpoint_path=Path(
            release["checkpoint_path"]
        ),
        statistics_path=Path(
            release["latent_statistics_path"]
        ),
        device="mps",
    )

    assert generator.checkpoint_epoch == (
        release["checkpoint_epoch"]
    )

    fingerprints = load_training_fingerprints()

    character_records, character_samples = (
        evaluate_characters(
            generator,
            release,
            evaluation,
            fingerprints,
        )
    )

    text_records, text_samples = evaluate_text(
        generator,
        release,
        evaluation,
        fingerprints,
    )

    reproducibility = evaluate_reproducibility(
        generator,
        release,
        evaluation["text_prompts"],
    )

    character_answer_key = create_character_review(
        character_samples,
        evaluation["review_random_seed"],
    )

    text_answer_key = create_text_review(
        text_samples,
        evaluation["review_random_seed"] + 1,
    )

    write_json(
        OUTPUT_DIRECTORY / "review_answer_key.json",
        {
            "characters": character_answer_key,
            "text": text_answer_key,
        },
    )

    review_template = {
        "characters": [
            {
                "review_id": record["review_id"],
                "recognized_text": None,
            }
            for record in character_answer_key
        ],
        "text": [
            {
                "review_id": record["review_id"],
                "recognized_text": None,
            }
            for record in text_answer_key
        ],
    }

    write_json(
        OUTPUT_DIRECTORY / "review_responses.json",
        review_template,
    )

    character_matches = sum(
        record["exact_training_match"]
        for record in character_records
    )

    text_matches = sum(
        record["exact_training_matches"]
        for record in text_records
    )

    generated_text_characters = sum(
        record["character_count"]
        for record in text_records
    )

    summary = {
        "release_version": release["release_version"],
        "checkpoint_epoch": generator.checkpoint_epoch,
        "release_configuration_sha256": (
            calculate_file_fingerprint(RELEASE_PATH)
        ),
        "evaluation_prompts_sha256": (
            calculate_file_fingerprint(PROMPTS_PATH)
        ),
        "unseen_prompt_verification": unseen,
        "character_evaluation": {
            "generated_samples": len(character_records),
            "character_classes": len(
                set(
                    record["character"]
                    for record in character_records
                )
            ),
            "valid_trajectories": len(character_records),
            "mean_stroke_count": float(
                np.mean([
                    record["stroke_count"]
                    for record in character_records
                ])
            ),
            "exact_training_matches": character_matches,
            "blind_readability_status": "pending",
        },
        "text_evaluation": {
            "generated_samples": len(text_records),
            "generated_characters": generated_text_characters,
            "valid_trajectories": len(text_records),
            "mean_generation_seconds": float(
                np.mean([
                    record["generation_seconds"]
                    for record in text_records
                ])
            ),
            "maximum_generation_seconds": max(
                record["generation_seconds"]
                for record in text_records
            ),
            "png_exports": len(text_records),
            "svg_exports": len(text_records),
            "exact_training_matches": text_matches,
            "blind_transcription_status": "pending",
        },
        "training_reproduction": {
            "character_trajectories_compared": (
                len(character_records)
                + generated_text_characters
            ),
            "exact_matches": (
                character_matches + text_matches
            ),
            "comparison": (
                "exact_float32_local_coordinates"
                "_and_stroke_endings"
            ),
        },
        "reproducibility": {
            "evaluated_prompts": len(reproducibility),
            "same_seed_matches": sum(
                record["same_seed_exact_match"]
                for record in reproducibility
            ),
            "different_seed_distinct": sum(
                record["different_seed_distinct"]
                for record in reproducibility
            ),
        },
        "human_review_status": "pending",
    }

    write_json(
        REPORT_DIRECTORY / "automated_summary.json",
        summary,
    )

    write_json(
        REPORT_DIRECTORY / "character_results.json",
        character_records,
    )

    write_json(
        REPORT_DIRECTORY / "text_results.json",
        text_records,
    )

    write_json(
        REPORT_DIRECTORY / "reproducibility_results.json",
        reproducibility,
    )

    print("\n=== AUTOMATED EVALUATION RESULTS ===")

    print(json.dumps(summary, indent=2))

    print("\nReports:", REPORT_DIRECTORY)
    print("Blind review artifacts:", OUTPUT_DIRECTORY)


if __name__ == "__main__":
    main()
