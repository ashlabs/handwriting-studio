
"""Evaluate text conditioning through controlled validation ablations.

Ground-truth decoder inputs and trajectory targets remain unchanged.
Only the character tokens supplied to the text encoder are modified.
"""

import json
from collections import defaultdict
from pathlib import Path

import torch

from handwriting_studio.data_pipeline import create_data_loader
from handwriting_studio.inference_loader import (
    load_inference_resources,
)
from handwriting_studio.trajectory_loss import (
    TrajectoryLoss,
    TrajectoryLossConfiguration,
)


CHECKPOINT_PATH = Path("checkpoints/baseline/best.pt")

OUTPUT_DIRECTORY = Path(
    "outputs/text_conditioning_diagnostics"
)


def build_alternative_texts(
    texts: list[str],
) -> dict[str, str]:
    """Assign a different prompt of the same character length."""
    texts_by_length: dict[int, set[str]] = defaultdict(set)

    for text in texts:
        texts_by_length[len(text)].add(text)

    alternatives = {}

    for group in texts_by_length.values():
        ordered_texts = sorted(group)

        for index, text in enumerate(ordered_texts):
            alternatives[text] = ordered_texts[
                (index + 1) % len(ordered_texts)
            ]

    return alternatives


@torch.no_grad()
def main() -> None:
    """Evaluate correct, reversed, and mismatched text conditioning."""
    resources = load_inference_resources(
        checkpoint_path=CHECKPOINT_PATH,
        device="mps",
    )

    model = resources.generator.model
    tokenizer = resources.generator.tokenizer
    device = resources.generator.device

    model.eval()

    loss_configuration = TrajectoryLossConfiguration(
        **json.loads(
            Path("configs/loss_weighted.json").read_text(
                encoding="utf-8"
            )
        )
    )

    loss_function = TrajectoryLoss(
        loss_configuration
    ).to(device)

    pipeline = create_data_loader("validation")

    manifest = json.loads(
        Path(
            "data/processed/partitions/validation.json"
        ).read_text(encoding="utf-8")
    )

    texts = [
        record["text"]
        for record in manifest
    ]

    alternatives = build_alternative_texts(texts)

    conditions = (
        "correct_text",
        "reversed_text",
        "mismatched_text",
    )

    accumulators = {
        condition: {
            "coordinate_loss_sum": 0.0,
            "stroke_end_loss_sum": 0.0,
            "sequence_end_loss_sum": 0.0,
            "coordinate_point_count": 0,
            "termination_point_count": 0,
            "changed_text_count": 0,
        }
        for condition in conditions
    }

    sample_count = 0
    batch_count = 0

    print("=== TEXT CONDITIONING DIAGNOSTIC ===")
    print("Checkpoint epoch:", resources.checkpoint_epoch)
    print("Device:", device)

    for cpu_batch in pipeline.data_loader:
        batch = cpu_batch.to(device)

        condition_tokens = {
            condition: cpu_batch.text_tokens.clone()
            for condition in conditions
        }

        for row_index, sample_index in enumerate(
            cpu_batch.sample_indices.tolist()
        ):
            original_text = texts[sample_index]

            text_length = int(
                cpu_batch.text_lengths[row_index].item()
            )

            original_tokens = (
                cpu_batch.text_tokens[
                    row_index, :text_length
                ].tolist()
            )

            assert tokenizer.decode(
                original_tokens
            ) == original_text

            replacement_texts = {
                "reversed_text": original_text[::-1],
                "mismatched_text": alternatives[original_text],
            }

            for condition, replacement in (
                replacement_texts.items()
            ):
                replacement_tokens = tokenizer.encode(
                    replacement
                )

                # Preserve BOS, EOS, sequence length, and padding.
                assert len(replacement_tokens) == text_length

                condition_tokens[condition][
                    row_index, :text_length
                ] = torch.tensor(
                    replacement_tokens,
                    dtype=torch.int64,
                )

                if replacement != original_text:
                    accumulators[condition][
                        "changed_text_count"
                    ] += 1

        for condition in conditions:
            text_tokens = condition_tokens[
                condition
            ].to(device)

            distribution = model(
                text_tokens=text_tokens,
                decoder_inputs=batch.decoder_inputs,
                text_padding_mask=batch.text_padding_mask,
                trajectory_padding_mask=(
                    batch.trajectory_padding_mask
                ),
            )

            result = loss_function(
                distribution=distribution,
                trajectory_targets=batch.trajectory_targets,
                trajectory_padding_mask=(
                    batch.trajectory_padding_mask
                ),
            )

            coordinate_count = int(
                result.coordinate_point_count.item()
            )

            termination_count = int(
                result.termination_point_count.item()
            )

            accumulator = accumulators[condition]

            accumulator["coordinate_loss_sum"] += (
                result.coordinate_loss.item()
                * coordinate_count
            )

            accumulator["stroke_end_loss_sum"] += (
                result.stroke_end_loss.item()
                * termination_count
            )

            accumulator["sequence_end_loss_sum"] += (
                result.sequence_end_loss.item()
                * termination_count
            )

            accumulator["coordinate_point_count"] += (
                coordinate_count
            )

            accumulator["termination_point_count"] += (
                termination_count
            )

        sample_count += batch.batch_size
        batch_count += 1

        if batch_count % 50 == 0:
            print(
                f"Processed {batch_count} validation batches",
                flush=True,
            )

    results = {}

    for condition, accumulator in accumulators.items():
        coordinate_loss = (
            accumulator["coordinate_loss_sum"]
            / accumulator["coordinate_point_count"]
        )

        stroke_end_loss = (
            accumulator["stroke_end_loss_sum"]
            / accumulator["termination_point_count"]
        )

        sequence_end_loss = (
            accumulator["sequence_end_loss_sum"]
            / accumulator["termination_point_count"]
        )

        total_loss = (
            loss_configuration.coordinate_loss_weight
            * coordinate_loss
            + loss_configuration.stroke_end_loss_weight
            * stroke_end_loss
            + loss_configuration.sequence_end_loss_weight
            * sequence_end_loss
        )

        results[condition] = {
            "total_loss": total_loss,
            "coordinate_loss": coordinate_loss,
            "stroke_end_loss": stroke_end_loss,
            "sequence_end_loss": sequence_end_loss,
            "coordinate_point_count": (
                accumulator["coordinate_point_count"]
            ),
            "termination_point_count": (
                accumulator["termination_point_count"]
            ),
            "changed_text_count": (
                accumulator["changed_text_count"]
            ),
        }

    baseline = results["correct_text"]

    for condition, result in results.items():
        result["total_loss_change"] = (
            result["total_loss"]
            - baseline["total_loss"]
        )

        result["coordinate_loss_change"] = (
            result["coordinate_loss"]
            - baseline["coordinate_loss"]
        )

    assert sample_count == len(pipeline.dataset)
    assert batch_count == len(pipeline.data_loader)

    for result in results.values():
        assert result["coordinate_point_count"] == 717089
        assert result["termination_point_count"] == 719836

    summary = {
        "experiment": "text_conditioning_ablation",
        "checkpoint_epoch": resources.checkpoint_epoch,
        "checkpoint_validation_loss": (
            resources.validation_loss
        ),
        "sample_count": sample_count,
        "batch_count": batch_count,
        "results": results,
    }

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = OUTPUT_DIRECTORY / "summary.json"

    destination.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n=== CONDITIONING RESULTS ===")
    print(json.dumps(summary, indent=2, allow_nan=False))

    print("\nReport:", destination)


if __name__ == "__main__":
    main()
