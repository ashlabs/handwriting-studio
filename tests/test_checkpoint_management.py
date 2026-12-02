"""Regression tests for model selection and checkpoint persistence."""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from handwriting_studio.checkpoint_management import (
    load_training_checkpoint,
    save_checkpoint,
)
from handwriting_studio.model_selection import ModelSelectionState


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
