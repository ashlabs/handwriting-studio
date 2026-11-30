
"""Reusable training and validation execution for handwriting models.

The engine executes individual epochs without managing experiment
checkpoints or early stopping. Validation execution does not update
model parameters.
"""

import math
import time
from itertools import islice
from typing import Literal

import torch
from torch import nn

from handwriting_studio.data_pipeline import HandwritingDataLoader
from handwriting_studio.handwriting_model import HandwritingModel
from handwriting_studio.training_configuration import (
    TrainingConfiguration,
)
from handwriting_studio.training_metrics import EpochMetrics
from handwriting_studio.trajectory_loss import TrajectoryLoss


EpochMode = Literal["training", "validation"]


def synchronize_device(device: torch.device) -> None:
    """Synchronize accelerator execution for accurate timing."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_training_device(
    configuration: TrainingConfiguration,
) -> torch.device:
    """Resolve the configured device without silent fallback."""
    device = torch.device(configuration.device)

    if (
        device.type == "mps"
        and not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS device is unavailable")

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA device is unavailable")

    return device


def create_optimizer(
    model: HandwritingModel,
    configuration: TrainingConfiguration,
) -> torch.optim.AdamW:
    """Construct the configured AdamW optimizer."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=configuration.learning_rate,
        weight_decay=configuration.weight_decay,
        betas=configuration.adam_betas,
        eps=configuration.adam_epsilon,
    )


def execute_epoch(
    model: HandwritingModel,
    loss_function: TrajectoryLoss,
    pipeline: HandwritingDataLoader,
    configuration: TrainingConfiguration,
    device: torch.device,
    mode: EpochMode,
    epoch: int,
    optimizer: torch.optim.Optimizer | None = None,
    maximum_batches: int | None = None,
) -> dict[str, object]:
    """Execute one training or validation epoch.

    Args:
        model: Conditional handwriting generation model.
        loss_function: Probabilistic trajectory objective.
        pipeline: Partition-specific handwriting data loader.
        configuration: Training and optimization settings.
        device: Execution device.
        mode: Training or validation execution.
        epoch: Zero-based epoch index.
        optimizer: Required for training; prohibited for validation.
        maximum_batches: Optional limit for diagnostic execution.

    Returns:
        Aggregate losses, classification metrics, distribution
        diagnostics, gradient metrics, and execution statistics.
    """
    if mode not in ("training", "validation"):
        raise ValueError("Invalid epoch execution mode")

    if pipeline.partition != mode:
        raise ValueError(
            "Data partition does not match execution mode"
        )

    if type(epoch) is not int or epoch < 0:
        raise ValueError(
            "Epoch index must be a nonnegative integer"
        )

    if maximum_batches is not None and (
        type(maximum_batches) is not int
        or maximum_batches <= 0
    ):
        raise ValueError(
            "Maximum batches must be a positive integer"
        )

    is_training = mode == "training"

    if is_training and optimizer is None:
        raise ValueError(
            "Training requires an optimizer"
        )

    if not is_training and optimizer is not None:
        raise ValueError(
            "Validation must not receive an optimizer"
        )

    pipeline.set_epoch(epoch)

    model.train(is_training)

    metrics = EpochMetrics(
        loss_configuration=loss_function.configuration,
        minimum_log_standard_deviation=(
            model.configuration.minimum_log_standard_deviation
        ),
        maximum_log_standard_deviation=(
            model.configuration.maximum_log_standard_deviation
        ),
    )

    number_of_batches = len(pipeline.data_loader)

    if maximum_batches is not None:
        number_of_batches = min(
            number_of_batches,
            maximum_batches,
        )

    batches = islice(
        pipeline.data_loader,
        number_of_batches,
    )

    synchronize_device(device)
    start_time = time.perf_counter()

    with torch.set_grad_enabled(is_training):
        for batch_index, cpu_batch in enumerate(
            batches,
            start=1,
        ):
            batch = cpu_batch.to(device)

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            distribution = model(
                text_tokens=batch.text_tokens,
                decoder_inputs=batch.decoder_inputs,
                text_padding_mask=batch.text_padding_mask,
                trajectory_padding_mask=(
                    batch.trajectory_padding_mask
                ),
            )

            loss_result = loss_function(
                distribution=distribution,
                trajectory_targets=batch.trajectory_targets,
                trajectory_padding_mask=(
                    batch.trajectory_padding_mask
                ),
            )

            component_losses = torch.stack([
                loss_result.total_loss,
                loss_result.coordinate_loss,
                loss_result.stroke_end_loss,
                loss_result.sequence_end_loss,
            ])

            if not torch.isfinite(
                component_losses
            ).all().item():
                raise FloatingPointError(
                    f"Nonfinite loss in {mode} epoch "
                    f"{epoch + 1}, batch {batch_index}"
                )

            gradient_norm = None

            if optimizer is not None:
                loss_result.total_loss.backward()

                gradient_norm = float(
                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=(
                            configuration.maximum_gradient_norm
                        ),
                        error_if_nonfinite=True,
                    ).item()
                )

                optimizer.step()

            metrics.update(
                loss_result=loss_result,
                distribution=distribution,
                trajectory_targets=batch.trajectory_targets,
                trajectory_padding_mask=(
                    batch.trajectory_padding_mask
                ),
                gradient_norm=gradient_norm,
                gradient_clipping_threshold=(
                    configuration.maximum_gradient_norm
                ),
            )

            if (
                batch_index % configuration.logging_interval == 0
                or batch_index == number_of_batches
            ):
                current_metrics = metrics.summarize()

                print(
                    f"{mode.capitalize()} "
                    f"epoch {epoch + 1} | "
                    f"Batch {batch_index}/{number_of_batches} | "
                    f"Loss: "
                    f"{current_metrics['total_loss']:.5f} | "
                    f"Coordinate: "
                    f"{current_metrics['coordinate_loss']:.5f}",
                    flush=True,
                )

    synchronize_device(device)

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    summary = metrics.summarize()

    if not all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    ):
        raise FloatingPointError(
            f"Nonfinite model parameters after {mode} epoch"
        )

    if not math.isfinite(float(summary["total_loss"])):
        raise FloatingPointError(
            f"Nonfinite aggregated loss after {mode} epoch"
        )

    if summary["batch_count"] != number_of_batches:
        raise RuntimeError(
            "Executed batch count differs from expected count"
        )

    if number_of_batches == len(pipeline.data_loader):
        if summary["sample_count"] != len(pipeline.dataset):
            raise RuntimeError(
                "Completed epoch does not cover the partition"
            )

    return {
        "mode": mode,
        "epoch": epoch + 1,
        **summary,
        "elapsed_seconds": elapsed_seconds,
        "samples_per_second": (
            int(summary["sample_count"]) / elapsed_seconds
        ),
        "trajectory_points_per_second": (
            int(summary["termination_point_count"])
            / elapsed_seconds
        ),
    }
