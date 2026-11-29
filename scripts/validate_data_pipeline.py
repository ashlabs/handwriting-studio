
"""Validate complete epoch-level handwriting data consumption.

All primary dataset partitions are traversed through the reusable
DataLoader interface. Sample coverage, sequence counts, padding,
teacher-forcing alignment, and deterministic ordering are verified.

Only aggregate pipeline statistics are persisted.
"""

import json
import time
from collections import Counter
from pathlib import Path

import torch

from handwriting_studio.data_pipeline import (
    DataLoaderConfiguration,
    PartitionName,
    create_data_loader,
)


REPORT_PATH = Path(
    "reports/data_pipeline/summary.json"
)

PREPARATION_REPORT_PATH = Path(
    "reports/training_data_preparation/summary.json"
)


def validate_partition(
    partition: PartitionName,
    expected_statistics: dict,
    configuration: DataLoaderConfiguration,
) -> dict:
    """Validate a complete DataLoader traversal.

    Returns:
        Aggregate statistics describing sample coverage,
        batch allocation, and numerical consistency.
    """
    pipeline = create_data_loader(
        partition=partition,
        configuration=configuration,
    )

    sample_counts: Counter[int] = Counter()

    batch_count = 0
    valid_text_tokens = 0
    allocated_text_tokens = 0

    valid_trajectory_points = 0
    allocated_trajectory_points = 0

    attention_cost_proxy = 0

    maximum_trajectory_length = 0

    start_time = time.perf_counter()

    for batch in pipeline.data_loader:
        batch_count += 1

        sample_counts.update(
            batch.sample_indices.tolist()
        )

        valid_text_tokens += int(
            (~batch.text_padding_mask).sum().item()
        )

        allocated_text_tokens += (
            batch.text_tokens.numel()
        )

        valid_trajectory_points += int(
            batch.valid_trajectory_mask.sum().item()
        )

        allocated_trajectory_points += (
            batch.trajectory_padding_mask.numel()
        )

        padded_length = (
            batch.trajectory_targets.shape[1]
        )

        attention_cost_proxy += (
            batch.batch_size * padded_length**2
        )

        maximum_trajectory_length = max(
            maximum_trajectory_length,
            padded_length,
        )

        # Validate dynamic padding dimensions.
        assert batch.text_tokens.shape[1] == (
            batch.text_lengths.max().item()
        )

        assert padded_length == (
            batch.trajectory_lengths.max().item()
        )

        assert batch.decoder_inputs.shape == (
            batch.batch_size,
            padded_length,
            5,
        )

        assert batch.trajectory_targets.shape == (
            batch.batch_size,
            padded_length,
            4,
        )

        # Validate masks and sequence-start representation.
        assert torch.equal(
            (~batch.text_padding_mask).sum(dim=1),
            batch.text_lengths,
        )

        assert torch.equal(
            batch.valid_trajectory_mask.sum(dim=1),
            batch.trajectory_lengths,
        )

        assert torch.all(
            batch.decoder_inputs[:, 0, :4] == 0
        )

        assert torch.all(
            batch.decoder_inputs[:, 0, 4] == 1
        )

        assert torch.all(
            batch.decoder_inputs[:, 1:, 4] == 0
        )

        # Verify teacher-forcing alignment at all valid positions.
        shifted_valid_mask = (
            batch.valid_trajectory_mask[:, 1:]
        )

        assert torch.equal(
            batch.decoder_inputs[:, 1:, :4][
                shifted_valid_mask
            ],
            batch.trajectory_targets[:, :-1][
                shifted_valid_mask
            ],
        )

        # Validate padded values.
        assert torch.all(
            batch.text_tokens[
                batch.text_padding_mask
            ] == 0
        )

        assert torch.all(
            batch.trajectory_targets[
                batch.trajectory_padding_mask
            ] == 0
        )

        assert torch.all(
            batch.decoder_inputs[
                batch.trajectory_padding_mask
            ] == 0
        )

        assert torch.isfinite(
            batch.decoder_inputs
        ).all()

        assert torch.isfinite(
            batch.trajectory_targets
        ).all()

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    # Verify reproducible ordering without repeating
    # tensor collation for additional epochs.
    pipeline.set_epoch(0)

    first_epoch_batches = list(
        pipeline.batch_sampler
    )

    pipeline.set_epoch(1)

    second_epoch_batches = list(
        pipeline.batch_sampler
    )

    epoch_ordering_matches_policy = (
        first_epoch_batches != second_epoch_batches
        if partition == "training"
        else first_epoch_batches == second_epoch_batches
    )

    pipeline.set_epoch(0)

    restored_epoch_batches = list(
        pipeline.batch_sampler
    )

    acceptance_checks = {
        "complete_sample_coverage": (
            sample_counts == Counter(
                range(len(pipeline.dataset))
            )
        ),
        "record_count_matches": (
            sum(sample_counts.values())
            == expected_statistics["records"]
        ),
        "batch_count_matches": (
            batch_count == len(pipeline.data_loader)
        ),
        "text_token_count_matches": (
            valid_text_tokens
            == expected_statistics["text_tokens"]
        ),
        "trajectory_point_count_matches": (
            valid_trajectory_points
            == expected_statistics["trajectory_points"]
        ),
        "maximum_trajectory_length_matches": (
            maximum_trajectory_length
            == expected_statistics[
                "maximum_trajectory_length"
            ]
        ),
        "epoch_ordering_matches_policy": (
            epoch_ordering_matches_policy
        ),
        "epoch_ordering_is_reproducible": (
            first_epoch_batches
            == restored_epoch_batches
        ),
        "batch_tensor_validation": True,
    }

    if not all(acceptance_checks.values()):
        failed_checks = [
            name
            for name, passed in acceptance_checks.items()
            if not passed
        ]

        raise ValueError(
            f"{partition} pipeline validation failed: "
            + ", ".join(failed_checks)
        )

    statistics = {
        "records": sum(sample_counts.values()),
        "batches": batch_count,
        "valid_text_tokens": valid_text_tokens,
        "allocated_text_tokens": allocated_text_tokens,
        "text_padding_percentage": (
            100 * (
                allocated_text_tokens
                - valid_text_tokens
            ) / allocated_text_tokens
        ),
        "valid_trajectory_points": (
            valid_trajectory_points
        ),
        "allocated_trajectory_points": (
            allocated_trajectory_points
        ),
        "trajectory_padding_percentage": (
            100 * (
                allocated_trajectory_points
                - valid_trajectory_points
            ) / allocated_trajectory_points
        ),
        "maximum_trajectory_length": (
            maximum_trajectory_length
        ),
        "attention_cost_proxy": attention_cost_proxy,
        "acceptance_checks": acceptance_checks,
    }

    print(f"\n=== {partition.upper()} ===")
    print(json.dumps(statistics, indent=2))

    print(
        "CPU traversal time:",
        f"{elapsed_seconds:.2f} seconds",
    )

    print(
        "Sample throughput:",
        f"{len(pipeline.dataset) / elapsed_seconds:.2f}",
        "samples/second",
    )

    return statistics


def main() -> None:
    """Validate and summarize all primary dataset partitions."""
    configuration = DataLoaderConfiguration(
        batch_size=8,
        bucket_size_multiplier=100,
        random_seed=42,
        num_workers=0,
    )

    with PREPARATION_REPORT_PATH.open(
        encoding="utf-8"
    ) as report_file:
        preparation_report = json.load(report_file)

    partition_names: tuple[PartitionName, ...] = (
        "training",
        "validation",
        "testing",
    )

    partition_results = {}

    for partition in partition_names:
        partition_results[partition] = (
            validate_partition(
                partition=partition,
                expected_statistics=(
                    preparation_report[
                        "partitions"
                    ][partition]
                ),
                configuration=configuration,
            )
        )

    total_records = sum(
        result["records"]
        for result in partition_results.values()
    )

    total_batches = sum(
        result["batches"]
        for result in partition_results.values()
    )

    total_checks = sum(
        len(result["acceptance_checks"])
        for result in partition_results.values()
    )

    passed_checks = sum(
        sum(result["acceptance_checks"].values())
        for result in partition_results.values()
    )

    assert total_records == 27635

    summary = {
        "configuration": {
            "batch_size": configuration.batch_size,
            "bucket_size_multiplier": (
                configuration.bucket_size_multiplier
            ),
            "random_seed": configuration.random_seed,
            "num_workers": configuration.num_workers,
            "drop_last": False,
        },
        "total_records": total_records,
        "total_batches": total_batches,
        "acceptance_checks_passed": passed_checks,
        "acceptance_checks_total": total_checks,
        "partitions": partition_results,
    }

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

    print("\n=== DATA PIPELINE INTEGRATION RESULT ===")
    print("Total records:", total_records)
    print("Total batches:", total_batches)
    print(
        "Acceptance checks:",
        f"{passed_checks}/{total_checks}",
    )
    print("Report:", REPORT_PATH)
    print("All pipeline checks: PASS")


if __name__ == "__main__":
    main()
