
"""Local checkpoint persistence for handwriting model training.

Checkpoints preserve model parameters, optimizer state, experiment
provenance, model selection state, training history, and random
number generator states.

Checkpoint files are written atomically to reduce the risk of
incomplete files following an interrupted write.
"""

import hashlib
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from handwriting_studio.model_selection import (
    ModelSelectionState,
)


CHECKPOINT_FORMAT_VERSION = 1


def calculate_configuration_fingerprint(
    path: Path,
) -> str:
    """Calculate a SHA-256 fingerprint for a configuration file."""
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def capture_random_states(
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Capture PyTorch random states used during training."""
    states = {
        "cpu": torch.get_rng_state(),
    }

    if device.type == "mps":
        states["mps"] = torch.mps.get_rng_state()

    elif device.type == "cuda":
        states["cuda"] = torch.cuda.get_rng_state(device)

    return states


def restore_random_states(
    states: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    """Restore saved PyTorch random generator states."""
    torch.set_rng_state(states["cpu"].cpu())

    if device.type == "mps":
        torch.mps.set_rng_state(states["mps"].cpu())

    elif device.type == "cuda":
        torch.cuda.set_rng_state(
            states["cuda"].cpu(),
            device=device,
        )


def atomic_save(
    payload: dict[str, Any],
    destination: Path,
) -> None:
    """Write a checkpoint before atomically replacing its destination."""
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )

    os.close(descriptor)

    temporary_path = Path(temporary_name)

    try:
        torch.save(payload, temporary_path)

        os.replace(
            temporary_path,
            destination,
        )
    finally:
        temporary_path.unlink(missing_ok=True)


def save_checkpoint(
    destination: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    selection_state: ModelSelectionState,
    training_history: list[dict[str, Any]],
    provenance: dict[str, Any],
    device: torch.device,
) -> None:
    """Persist all state required for epoch-level training resumption."""
    if selection_state.completed_epochs <= 0:
        raise ValueError(
            "Cannot save a completed-epoch checkpoint "
            "before training"
        )

    if len(training_history) != selection_state.completed_epochs:
        raise ValueError(
            "Training history does not match completed epochs"
        )

    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "selection_state": asdict(selection_state),
        "training_history": training_history,
        "provenance": provenance,
        "random_states": capture_random_states(device),
        "training_device": str(device),
    }

    atomic_save(
        payload=payload,
        destination=destination,
    )


def load_training_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_provenance: dict[str, Any],
    device: torch.device,
) -> tuple[ModelSelectionState, list[dict[str, Any]]]:
    """Restore a compatible local training checkpoint.

    Configuration and device compatibility are checked before
    restoring model parameters and optimizer state.

    Returns:
        Restored model selection state and epoch history.
    """
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if payload["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Unsupported checkpoint format version"
        )

    if payload["provenance"] != expected_provenance:
        raise ValueError(
            "Checkpoint provenance does not match "
            "the current training configuration"
        )

    if payload["training_device"] != str(device):
        raise ValueError(
            "Checkpoint training device does not match"
        )

    selection_state = ModelSelectionState(
        **payload["selection_state"]
    )

    training_history = payload["training_history"]

    if (
        len(training_history)
        != selection_state.completed_epochs
    ):
        raise ValueError(
            "Checkpoint history does not match completed epochs"
        )

    model.load_state_dict(
        payload["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        payload["optimizer_state_dict"]
    )

    restore_random_states(
        states=payload["random_states"],
        device=device,
    )

    return selection_state, training_history
