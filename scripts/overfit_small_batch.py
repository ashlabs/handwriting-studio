
"""Evaluate handwriting model learning on a fixed training batch.

A freshly initialized model is repeatedly optimized using the same
training samples. Dropout is disabled to establish a controlled
learning-capacity experiment.

The experiment records aggregate loss components, gradient norms,
and teacher-forced termination classification metrics.

Results do not establish generalization or autoregressive
handwriting quality.
"""

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn

from handwriting_studio.batch_collation import (
    HandwritingBatch,
)
from handwriting_studio.data_pipeline import (
    create_data_loader,
)
from handwriting_studio.handwriting_model import (
    HandwritingModel,
)
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)
from handwriting_studio.trajectory_loss import (
    TrajectoryLoss,
    TrajectoryLossConfiguration,
    TrajectoryLossResult,
)


RANDOM_SEED = 42

NUMBER_OF_STEPS = 300
EVALUATION_INTERVAL = 25

LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.01
MAXIMUM_GRADIENT_NORM = 1.0

TERMINATION_THRESHOLD = 0.5

MODEL_CONFIGURATION_PATH = Path(
    "configs/model_baseline.json"
)

LOSS_CONFIGURATION_PATH = Path(
    "configs/loss_baseline.json"
)

REPORT_PATH = Path(
    "reports/small_batch_overfitting/summary.json"
)


def calculate_binary_metrics(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, int | float]:
    """Calculate masked binary classification metrics.

    Probabilities at or above the configured threshold are
    classified as positive predictions.
    """
    predictions = (
        probabilities[valid_mask]
        >= TERMINATION_THRESHOLD
    )

    positive_targets = (
        targets[valid_mask] == 1
    )

    true_positives = int(
        (predictions & positive_targets)
        .sum()
        .item()
    )

    false_positives = int(
        (predictions & ~positive_targets)
        .sum()
        .item()
    )

    true_negatives = int(
        (~predictions & ~positive_targets)
        .sum()
        .item()
    )

    false_negatives = int(
        (~predictions & positive_targets)
        .sum()
        .item()
    )

    precision_denominator = (
        true_positives + false_positives
    )

    recall_denominator = (
        true_positives + false_negatives
    )

    precision = (
        true_positives / precision_denominator
        if precision_denominator > 0
        else 0.0
    )

    recall = (
        true_positives / recall_denominator
        if recall_denominator > 0
        else 0.0
    )

    f1_score = (
        2.0 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "mean_positive_probability": (
            probabilities[valid_mask][positive_targets]
            .mean()
            .item()
            if recall_denominator > 0
            else 0.0
        ),
    }


def extract_loss_values(
    result: TrajectoryLossResult,
) -> dict[str, float]:
    """Convert scalar loss tensors into reporting values."""
    return {
        "total_loss": result.total_loss.item(),
        "coordinate_loss": result.coordinate_loss.item(),
        "stroke_end_loss": result.stroke_end_loss.item(),
        "sequence_end_loss": result.sequence_end_loss.item(),
    }


def evaluate_model(
    model: HandwritingModel,
    loss_function: TrajectoryLoss,
    batch: HandwritingBatch,
) -> dict:
    """Evaluate fixed-batch loss and termination predictions."""
    model.eval()

    with torch.no_grad():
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

        loss_values = extract_loss_values(
            loss_result
        )

        # Evaluate both termination classifiers using an
        # unweighted objective for cross-experiment comparison.
        unweighted_loss_function = TrajectoryLoss().to(
            batch.trajectory_targets.device
            )
        
        unweighted_result = unweighted_loss_function(
            distribution=distribution,
            trajectory_targets=batch.trajectory_targets,
            trajectory_padding_mask=(
                batch.trajectory_padding_mask
                ),
        )

        loss_values["unweighted_stroke_end_loss"] = (
            unweighted_result.stroke_end_loss.item()
        )

        loss_values["unweighted_sequence_end_loss"] = (
            unweighted_result.sequence_end_loss.item()
        )

        stroke_end_metrics = (
            calculate_binary_metrics(
                probabilities=(
                    distribution.stroke_end_probabilities
                ),
                targets=batch.trajectory_targets[..., 2],
                valid_mask=batch.valid_trajectory_mask,
            )
        )

        sequence_end_metrics = (
            calculate_binary_metrics(
                probabilities=(
                    distribution.sequence_end_probabilities
                ),
                targets=batch.trajectory_targets[..., 3],
                valid_mask=batch.valid_trajectory_mask,
            )
        )

    if not all(
        math.isfinite(value)
        for value in loss_values.values()
    ):
        raise FloatingPointError(
            "Nonfinite evaluation loss"
        )

    return {
        **loss_values,
        "stroke_end_metrics": stroke_end_metrics,
        "sequence_end_metrics": sequence_end_metrics,
    }


def print_evaluation(
    step: int,
    evaluation: dict,
) -> None:
    """Display learning progress at evaluation checkpoints."""
    print(
        f"Step {step:>3} | "
        f"Total: {evaluation['total_loss']:>9.5f} | "
        f"Coordinates: "
        f"{evaluation['coordinate_loss']:>9.5f} | "
        f"Stroke: "
        f"{evaluation['stroke_end_loss']:>8.5f} | "
        f"Sequence: "
        f"{evaluation['sequence_end_loss']:>8.5f}",
        flush=True,
    )



def parse_arguments() -> argparse.Namespace:
    """Parse experiment configuration and report output arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate handwriting model learning "
            "on a fixed training batch."
        )
    )

    parser.add_argument(
        "--loss-config",
        type=Path,
        default=LOSS_CONFIGURATION_PATH,
        help="Path to the trajectory loss configuration.",
    )

    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPORT_PATH,
        help="Output path for aggregate experiment results.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=NUMBER_OF_STEPS,
        help="Number of optimization steps.",
    )

    arguments = parser.parse_args()

    if arguments.steps <= 0:
        parser.error(
            "Number of optimization steps must be positive."
        )

    return arguments



def main() -> None:
    """Execute the fixed-batch learning-capacity experiment."""
    arguments = parse_arguments()
    torch.manual_seed(RANDOM_SEED)

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS is required for this experiment"
        )

    device = torch.device("mps")

    baseline_configuration = (
        HandwritingModelConfiguration(
            **json.loads(
                MODEL_CONFIGURATION_PATH.read_text(
                    encoding="utf-8"
                )
            )
        )
    )

    # Disable dropout for this experiment without modifying
    # the persisted baseline architecture configuration.
    model_configuration = replace(
        baseline_configuration,
        dropout_probability=0.0,
    )

    loss_configuration = (
        TrajectoryLossConfiguration(
            **json.loads(
                arguments.loss_config.read_text(encoding="utf-8")
            )
        )
    )

    model = HandwritingModel(
        model_configuration
    ).to(device)

    loss_function = TrajectoryLoss(
        loss_configuration
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    pipeline = create_data_loader("training")

    batch = next(
        iter(pipeline.data_loader)
    ).to(device)

    print("=== SMALL-BATCH OVERFITTING EXPERIMENT ===")
    print("Device:", device)
    print("Samples:", batch.batch_size)
    print("Optimization steps:", arguments.steps)
    print("Learning rate:", LEARNING_RATE)
    print("Dropout:", model_configuration.dropout_probability)

    print(
        "Valid trajectory points:",
        batch.valid_trajectory_mask.sum().item(),
    )

    print(
        "Stroke-end targets:",
        int(
            batch.trajectory_targets[..., 2][
                batch.valid_trajectory_mask
            ].sum().item()
        ),
    )

    print(
        "Sequence-end targets:",
        int(
            batch.trajectory_targets[..., 3][
                batch.valid_trajectory_mask
            ].sum().item()
        ),
    )

    initial_evaluation = evaluate_model(
        model=model,
        loss_function=loss_function,
        batch=batch,
    )

    history = [
        {
            "step": 0,
            **initial_evaluation,
        }
    ]

    training_history = []

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
    }

    print("\n=== LEARNING PROGRESS ===")

    print_evaluation(
        step=0,
        evaluation=initial_evaluation,
    )

    torch.mps.synchronize()

    start_time = time.perf_counter()

    for step in range(1, arguments.steps + 1):
        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        distribution = model(
            text_tokens=batch.text_tokens,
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

        if not torch.isfinite(
            result.total_loss
        ).item():
            raise FloatingPointError(
                f"Nonfinite loss at step {step}"
            )

        result.total_loss.backward()

        gradient_norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAXIMUM_GRADIENT_NORM,
            error_if_nonfinite=True,
        ).item()

        optimizer.step()

        training_history.append({
            "step": step,
            **extract_loss_values(result),
            "gradient_norm_before_clipping":
                gradient_norm,
        })

        if (
            step % EVALUATION_INTERVAL == 0
            or step == arguments.steps
        ):
            evaluation = evaluate_model(
                model=model,
                loss_function=loss_function,
                batch=batch,
            )

            history.append({
                "step": step,
                **evaluation,
            })

            print_evaluation(
                step=step,
                evaluation=evaluation,
            )

    torch.mps.synchronize()

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    final_evaluation = history[-1]

    updated_parameter_tensors = sum(
        not torch.equal(
            parameter.detach(),
            initial_parameters[name],
        )
        for name, parameter
        in model.named_parameters()
    )

    finite_parameters = all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    )

    loss_reductions = {
        loss_name: (
            initial_evaluation[loss_name]
            - final_evaluation[loss_name]
        )
        for loss_name in (
            "total_loss",
            "coordinate_loss",
            "stroke_end_loss",
            "sequence_end_loss",
        )
    }

    acceptance_checks = {
        "all_optimization_steps_completed": (
            len(training_history)
            == arguments.steps
        ),
        "all_training_losses_finite": all(
            math.isfinite(record[loss_name])
            for record in training_history
            for loss_name in loss_reductions
        ),
        "all_gradient_norms_finite": all(
            math.isfinite(
                record["gradient_norm_before_clipping"]
            )
            for record in training_history
        ),
        "total_loss_reduced": (
            loss_reductions["total_loss"] > 0
        ),
        "coordinate_loss_reduced": (
            loss_reductions["coordinate_loss"] > 0
        ),
        "stroke_end_loss_reduced": (
            loss_reductions["stroke_end_loss"] > 0
        ),
        "sequence_end_loss_reduced": (
            loss_reductions["sequence_end_loss"] > 0
        ),
        "model_parameters_updated": (
            updated_parameter_tensors > 0
        ),
        "final_parameters_finite": (
            finite_parameters
        ),
    }

    summary = {
        "experiment": "small_batch_overfitting",
        "partition": "training",
        "model_configuration": asdict(
            model_configuration
        ),
        "loss_configuration": asdict(
            loss_configuration
        ),
        "optimization_configuration": {
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "maximum_gradient_norm":
                MAXIMUM_GRADIENT_NORM,
            "number_of_steps": arguments.steps,
            "evaluation_interval":
                EVALUATION_INTERVAL,
            "random_seed": RANDOM_SEED,
            "device": str(device),
            "batch_size": batch.batch_size,
            "termination_threshold":
                TERMINATION_THRESHOLD,
        },
        "valid_trajectory_points": int(
            batch.valid_trajectory_mask.sum().item()
        ),
        "initial_evaluation": initial_evaluation,
        "final_evaluation": final_evaluation,
        "loss_reductions": loss_reductions,
        "updated_parameter_tensors":
            updated_parameter_tensors,
        "evaluation_history": history,
        "training_history": training_history,
        "acceptance_checks": acceptance_checks,
    }

    arguments.report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.report_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n=== LOSS IMPROVEMENTS ===")

    for loss_name, reduction in (
        loss_reductions.items()
    ):
        print(
            f"{loss_name}: "
            f"{initial_evaluation[loss_name]:.6f}"
            f" -> "
            f"{final_evaluation[loss_name]:.6f}"
            f" | Reduction: {reduction:.6f}"
        )

    print("\n=== INITIAL TERMINATION METRICS ===")

    for metric_name in (
        "stroke_end_metrics",
        "sequence_end_metrics",
    ):
        print(metric_name)

        print(json.dumps(
            initial_evaluation[metric_name],
            indent=2,
        ))

    print("\n=== FINAL TERMINATION METRICS ===")

    for metric_name in (
        "stroke_end_metrics",
        "sequence_end_metrics",
    ):
        print(metric_name)

        print(json.dumps(
            final_evaluation[metric_name],
            indent=2,
        ))

    print("\n=== EXECUTION STATISTICS ===")

    print(
        "Elapsed seconds:",
        f"{elapsed_seconds:.2f}",
    )

    print(
        "Average seconds per step:",
        f"{elapsed_seconds / arguments.steps:.4f}",
    )

    print(
        "Updated parameter tensors:",
        updated_parameter_tensors,
    )

    print("\n=== ACCEPTANCE CHECKS ===")

    for check_name, passed in (
        acceptance_checks.items()
    ):
        status = "PASS" if passed else "FAIL"

        print(f"{status}: {check_name}")

    print("\n=== RESULT ===")

    print(
        "Acceptance checks:",
        f"{sum(acceptance_checks.values())}"
        f"/{len(acceptance_checks)}",
    )

    print("Report:", arguments.report_path)

    if not all(acceptance_checks.values()):
        raise SystemExit(
            "Small-batch overfitting acceptance criteria "
            "were not fully satisfied"
        )

    print("All small-batch overfitting checks: PASS")


if __name__ == "__main__":
    main()
