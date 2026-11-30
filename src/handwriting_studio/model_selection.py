
"""Validation-based checkpoint selection and early stopping."""

import math
from dataclasses import dataclass


@dataclass
class ModelSelectionState:
    """Track best validation performance and early stopping progress."""

    best_validation_loss: float | None = None
    best_epoch: int | None = None

    patience_reference_loss: float | None = None
    epochs_without_improvement: int = 0

    completed_epochs: int = 0

    def update(
        self,
        epoch: int,
        validation_loss: float,
        patience: int,
        minimum_improvement: float,
    ) -> tuple[bool, bool]:
        """Update model selection state after a completed epoch.

        Args:
            epoch: One-based completed epoch number.
            validation_loss: Aggregated validation objective.
            patience: Maximum epochs without meaningful improvement.
            minimum_improvement: Required decrease to reset patience.

        Returns:
            A tuple containing whether the current model is the
            best observed model and whether training should stop.
        """
        if type(epoch) is not int or (
            epoch != self.completed_epochs + 1
        ):
            raise ValueError(
                "Epochs must be completed sequentially"
            )

        if not math.isfinite(validation_loss):
            raise ValueError(
                "Validation loss must be finite"
            )

        if type(patience) is not int or patience <= 0:
            raise ValueError(
                "Patience must be a positive integer"
            )

        if (
            not math.isfinite(minimum_improvement)
            or minimum_improvement < 0
        ):
            raise ValueError(
                "Minimum improvement must be finite "
                "and nonnegative"
            )

        is_best_model = (
            self.best_validation_loss is None
            or validation_loss < self.best_validation_loss
        )

        if is_best_model:
            self.best_validation_loss = validation_loss
            self.best_epoch = epoch

        meaningful_improvement = (
            self.patience_reference_loss is None
            or (
                validation_loss < self.patience_reference_loss
                and (
                    self.patience_reference_loss
                    - validation_loss
                ) >= minimum_improvement
            )
        )

        if meaningful_improvement:
            self.patience_reference_loss = validation_loss
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        self.completed_epochs = epoch

        should_stop = (
            self.epochs_without_improvement >= patience
        )

        return is_best_model, should_stop
