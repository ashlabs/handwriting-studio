
"""Regression tests for training configuration, metrics, and checkpoints."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from handwriting_studio.checkpoint_management import (
    load_training_checkpoint,
    save_checkpoint,
)
from handwriting_studio.mixture_density_head import (
    TrajectoryDistribution,
)
from handwriting_studio.model_selection import ModelSelectionState
from handwriting_studio.training_configuration import (
    TrainingConfiguration,
)
from handwriting_studio.training_metrics import (
    BinaryClassificationMetrics,
    EpochMetrics,
)
from handwriting_studio.trajectory_loss import (
    TrajectoryLossConfiguration,
    TrajectoryLossResult,
)


def test_default_training_configuration() -> None:
    """Verify the default optimizer and training settings."""
    configuration = TrainingConfiguration()

    assert configuration.batch_size == 8
    assert configuration.learning_rate == 0.0003
    assert configuration.weight_decay == 0.01
    assert configuration.adam_betas == (0.9, 0.999)
    assert configuration.maximum_gradient_norm == 1.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch_size": 0},
        {"number_of_epochs": 0},
        {"bucket_size_multiplier": 0},
        {"num_workers": -1},
        {"random_seed": -1},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"weight_decay": -0.1},
        {"adam_beta1": 1.0},
        {"adam_beta2": -0.1},
        {"adam_epsilon": 0.0},
        {"maximum_gradient_norm": 0.0},
        {"early_stopping_patience": 0},
        {"early_stopping_minimum_improvement": -0.1},
        {"logging_interval": 0},
        {"device": "invalid"},
        {"checkpoint_directory": ""},
    ],
)
def test_invalid_training_configuration(
    overrides: dict,
) -> None:
    """Reject invalid training and optimizer configuration values."""
    with pytest.raises(ValueError):
        replace(
            TrainingConfiguration(),
            **overrides,
        )


def test_training_configuration_json_round_trip(
    tmp_path: Path,
) -> None:
    """Restore training settings from a persisted JSON configuration."""
    import json

    configuration = TrainingConfiguration(
        batch_size=16,
        number_of_epochs=5,
    )

    destination = tmp_path / "training.json"

    destination.write_text(
        json.dumps(asdict(configuration)),
        encoding="utf-8",
    )

    restored = TrainingConfiguration.from_json(
        destination
    )

    assert restored == configuration


def test_binary_classification_metrics() -> None:
    """Calculate confusion counts while excluding padded positions."""
    metrics = BinaryClassificationMetrics()

    metrics.update(
        probabilities=torch.tensor([
            [0.9, 0.8, 0.2, 0.1, 0.9]
        ]),
        targets=torch.tensor([
            [1, 0, 1, 0, 1]
        ]),
        valid_mask=torch.tensor([
            [True, True, True, True, False]
        ]),
    )

    summary = metrics.summarize()

    assert summary["true_positives"] == 1
    assert summary["false_positives"] == 1
    assert summary["true_negatives"] == 1
    assert summary["false_negatives"] == 1

    assert summary["precision"] == 0.5
    assert summary["recall"] == 0.5
    assert summary["f1_score"] == 0.5


def test_binary_metrics_accumulate_batches() -> None:
    """Aggregate confusion counts before calculating F1."""
    metrics = BinaryClassificationMetrics()

    metrics.update(
        probabilities=torch.tensor([[0.9, 0.9]]),
        targets=torch.tensor([[1, 0]]),
        valid_mask=torch.tensor([[True, True]]),
    )

    metrics.update(
        probabilities=torch.tensor([[0.9, 0.1]]),
        targets=torch.tensor([[1, 0]]),
        valid_mask=torch.tensor([[True, True]]),
    )

    summary = metrics.summarize()

    assert summary["true_positives"] == 2
    assert summary["false_positives"] == 1
    assert summary["true_negatives"] == 1
    assert summary["false_negatives"] == 0

    assert summary["precision"] == pytest.approx(2 / 3)
    assert summary["recall"] == 1.0
    assert summary["f1_score"] == pytest.approx(0.8)


def test_binary_metrics_zero_denominator() -> None:
    """Return defined metrics when no positive events occur."""
    metrics = BinaryClassificationMetrics()

    metrics.update(
        probabilities=torch.tensor([[0.1, 0.2]]),
        targets=torch.tensor([[0, 0]]),
        valid_mask=torch.tensor([[True, True]]),
    )

    summary = metrics.summarize()

    assert summary["precision"] == 0.0
    assert summary["recall"] == 0.0
    assert summary["f1_score"] == 0.0


def create_metric_batch(
    number_of_points: int,
    coordinate_loss: float,
    stroke_loss: float,
    sequence_loss: float,
) -> tuple[
    TrajectoryLossResult,
    TrajectoryDistribution,
    torch.Tensor,
    torch.Tensor,
]:
    """Construct controlled loss and distribution fixtures."""
    targets = torch.zeros(
        1, number_of_points, 4
    )

    targets[0, -1, 2:] = 1.0

    padding_mask = torch.zeros(
        1,
        number_of_points,
        dtype=torch.bool,
    )

    distribution = TrajectoryDistribution(
        mixture_logits=torch.zeros(
            1, number_of_points, 2
        ),
        coordinate_means=torch.zeros(
            1, number_of_points, 2, 2
        ),
        coordinate_log_standard_deviations=torch.zeros(
            1, number_of_points, 2, 2
        ),
        coordinate_correlations=torch.zeros(
            1, number_of_points, 2
        ),
        stroke_end_logits=torch.full(
            (1, number_of_points), -10.0
        ),
        sequence_end_logits=torch.full(
            (1, number_of_points), -10.0
        ),
    )

    loss_result = TrajectoryLossResult(
        total_loss=torch.tensor(
            coordinate_loss + stroke_loss + sequence_loss
        ),
        coordinate_loss=torch.tensor(coordinate_loss),
        stroke_end_loss=torch.tensor(stroke_loss),
        sequence_end_loss=torch.tensor(sequence_loss),
        coordinate_point_count=torch.tensor(
            number_of_points - 1
        ),
        termination_point_count=torch.tensor(
            number_of_points
        ),
    )

    return (
        loss_result,
        distribution,
        targets,
        padding_mask,
    )


def test_point_weighted_epoch_aggregation() -> None:
    """Weight loss components by their applicable point counts."""
    metrics = EpochMetrics(
        loss_configuration=TrajectoryLossConfiguration(),
        minimum_log_standard_deviation=-5.0,
        maximum_log_standard_deviation=3.0,
    )

    first_batch = create_metric_batch(
        number_of_points=3,
        coordinate_loss=2.0,
        stroke_loss=1.0,
        sequence_loss=0.5,
    )

    second_batch = create_metric_batch(
        number_of_points=7,
        coordinate_loss=1.0,
        stroke_loss=0.5,
        sequence_loss=0.25,
    )

    metrics.update(*first_batch)
    metrics.update(*second_batch)

    summary = metrics.summarize()

    expected_coordinate_loss = (
        2 * 2.0 + 6 * 1.0
    ) / 8

    expected_stroke_loss = (
        3 * 1.0 + 7 * 0.5
    ) / 10

    expected_sequence_loss = (
        3 * 0.5 + 7 * 0.25
    ) / 10

    assert summary["batch_count"] == 2
    assert summary["sample_count"] == 2
    assert summary["coordinate_point_count"] == 8
    assert summary["termination_point_count"] == 10

    assert summary["coordinate_loss"] == pytest.approx(
        expected_coordinate_loss
    )

    assert summary["stroke_end_loss"] == pytest.approx(
        expected_stroke_loss
    )

    assert summary["sequence_end_loss"] == pytest.approx(
        expected_sequence_loss
    )

    assert summary["total_loss"] == pytest.approx(
        expected_coordinate_loss
        + expected_stroke_loss
        + expected_sequence_loss
    )

    assert summary["gradient_metrics"] is None

    gaussian = summary["gaussian_scale_metrics"]

    assert gaussian["parameter_count"] == 32
    assert gaussian["mean_standard_deviation"] == 1.0


def test_gradient_metric_aggregation() -> None:
    """Aggregate pre-clipping gradient norms and clipping frequency."""
    metrics = EpochMetrics(
        loss_configuration=TrajectoryLossConfiguration(),
        minimum_log_standard_deviation=-5.0,
        maximum_log_standard_deviation=3.0,
    )

    batch = create_metric_batch(
        number_of_points=3,
        coordinate_loss=1.0,
        stroke_loss=1.0,
        sequence_loss=1.0,
    )

    for gradient_norm in (0.5, 2.0, 3.5):
        metrics.update(
            *batch,
            gradient_norm=gradient_norm,
            gradient_clipping_threshold=1.0,
        )

    summary = metrics.summarize()

    gradients = summary["gradient_metrics"]

    assert gradients["step_count"] == 3
    assert gradients["mean_gradient_norm"] == 2.0
    assert gradients["maximum_gradient_norm"] == 3.5
    assert gradients["clipped_step_count"] == 2

    assert gradients["clipped_step_fraction"] == pytest.approx(
        2 / 3
    )


def test_empty_epoch_rejected() -> None:
    """Reject metric summaries without observed trajectory points."""
    metrics = EpochMetrics(
        loss_configuration=TrajectoryLossConfiguration(),
        minimum_log_standard_deviation=-5.0,
        maximum_log_standard_deviation=3.0,
    )

    with pytest.raises(ValueError):
        metrics.summarize()


def test_best_model_and_early_stopping() -> None:
    """Distinguish lowest validation loss from meaningful improvement."""
    selection = ModelSelectionState()

    losses = [
        3.0,
        2.0,
        1.0,
        0.9995,
        1.01,
        1.02,
    ]

    decisions = [
        selection.update(
            epoch=epoch,
            validation_loss=loss,
            patience=3,
            minimum_improvement=0.001,
        )
        for epoch, loss in enumerate(losses, start=1)
    ]

    assert selection.best_epoch == 4
    assert selection.best_validation_loss == 0.9995
    assert selection.completed_epochs == 6
    assert selection.epochs_without_improvement == 3

    assert decisions[-1] == (False, True)


def test_negative_validation_loss_selection() -> None:
    """Support negative continuous-density training objectives."""
    selection = ModelSelectionState()

    selection.update(
        epoch=1,
        validation_loss=-1.0,
        patience=3,
        minimum_improvement=0.001,
    )

    is_best, should_stop = selection.update(
        epoch=2,
        validation_loss=-2.0,
        patience=3,
        minimum_improvement=0.001,
    )

    assert is_best
    assert not should_stop
    assert selection.best_epoch == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"epoch": 2},
        {"validation_loss": float("nan")},
        {"validation_loss": float("inf")},
        {"patience": 0},
        {"minimum_improvement": -0.1},
    ],
)
def test_invalid_model_selection_update(
    overrides: dict,
) -> None:
    """Reject invalid model selection updates."""
    selection = ModelSelectionState()

    arguments = {
        "epoch": 1,
        "validation_loss": 1.0,
        "patience": 3,
        "minimum_improvement": 0.001,
        **overrides,
    }

    with pytest.raises(ValueError):
        selection.update(**arguments)


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(),
                reason="MPS unavailable",
            ),
        ),
    ]
)
def execution_device(
    request: pytest.FixtureRequest,
) -> torch.device:
    """Provide supported checkpoint execution devices."""
    return torch.device(request.param)


def test_checkpoint_round_trip(
    tmp_path: Path,
    execution_device: torch.device,
) -> None:
    """Restore model, optimizer, selection, history, and random state."""
    torch.manual_seed(42)

    model = torch.nn.Linear(4, 2).to(
        execution_device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
    )

    inputs = torch.randn(
        8, 4, device=execution_device
    )

    targets = torch.randn(
        8, 2, device=execution_device
    )

    optimizer.zero_grad(set_to_none=True)

    loss = (
        model(inputs) - targets
    ).square().mean()

    loss.backward()
    optimizer.step()

    selection = ModelSelectionState()

    selection.update(
        epoch=1,
        validation_loss=1.0,
        patience=3,
        minimum_improvement=0.001,
    )

    history = [
        {
            "epoch": 1,
            "validation": {
                "total_loss": 1.0,
            },
        }
    ]

    provenance = {
        "configuration": "test_fixture",
    }

    destination = tmp_path / "latest.pt"

    save_checkpoint(
        destination=destination,
        model=model,
        optimizer=optimizer,
        selection_state=selection,
        training_history=history,
        provenance=provenance,
        device=execution_device,
    )

    expected_cpu_random = torch.rand(8)

    expected_device_random = torch.rand(
        8, device=execution_device
    )

    restored_model = torch.nn.Linear(4, 2).to(
        execution_device
    )

    restored_optimizer = torch.optim.AdamW(
        restored_model.parameters(),
        lr=0.0003,
    )

    restored_selection, restored_history = (
        load_training_checkpoint(
            checkpoint_path=destination,
            model=restored_model,
            optimizer=restored_optimizer,
            expected_provenance=provenance,
            device=execution_device,
        )
    )

    for original, restored in zip(
        model.parameters(),
        restored_model.parameters(),
    ):
        assert torch.equal(original, restored)

    original_state = optimizer.state_dict()
    restored_state = restored_optimizer.state_dict()

    assert (
        original_state["param_groups"]
        == restored_state["param_groups"]
    )

    for parameter_index, state in (
        original_state["state"].items()
    ):
        for name, value in state.items():
            restored_value = restored_state["state"][
                parameter_index
            ][name]

            if isinstance(value, torch.Tensor):
                assert torch.equal(value, restored_value)
            else:
                assert value == restored_value

    assert asdict(restored_selection) == asdict(selection)
    assert restored_history == history

    assert torch.equal(
        expected_cpu_random,
        torch.rand(8),
    )

    assert torch.equal(
        expected_device_random,
        torch.rand(8, device=execution_device),
    )

    with pytest.raises(ValueError, match="provenance"):
        load_training_checkpoint(
            checkpoint_path=destination,
            model=restored_model,
            optimizer=restored_optimizer,
            expected_provenance={
                "configuration": "incompatible",
            },
            device=execution_device,
        )

    restored_optimizer.zero_grad(set_to_none=True)

    resumed_loss = (
        restored_model(inputs) - targets
    ).square().mean()

    resumed_loss.backward()
    restored_optimizer.step()

    assert torch.isfinite(resumed_loss)

    save_checkpoint(
        destination=destination,
        model=restored_model,
        optimizer=restored_optimizer,
        selection_state=restored_selection,
        training_history=restored_history,
        provenance=provenance,
        device=execution_device,
    )

    assert list(tmp_path.iterdir()) == [destination]
