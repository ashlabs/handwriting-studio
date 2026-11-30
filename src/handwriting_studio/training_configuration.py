
"""Configuration for handwriting model training and validation."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfiguration:
    """Persisted training, optimization, and reporting settings."""

    random_seed: int = 42
    device: str = "mps"

    batch_size: int = 8
    bucket_size_multiplier: int = 100
    num_workers: int = 0

    number_of_epochs: int = 10

    learning_rate: float = 0.0003
    weight_decay: float = 0.01

    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8

    maximum_gradient_norm: float = 1.0

    early_stopping_patience: int = 3
    early_stopping_minimum_improvement: float = 0.001

    model_configuration_path: str = "configs/model_baseline.json"
    loss_configuration_path: str = "configs/loss_weighted.json"

    checkpoint_directory: str = "checkpoints/baseline"
    report_directory: str = "reports/baseline_training"

    logging_interval: int = 100

    def __post_init__(self) -> None:
        """Validate training configuration values."""
        positive_integer_fields = (
            "batch_size",
            "bucket_size_multiplier",
            "number_of_epochs",
            "early_stopping_patience",
            "logging_interval",
        )

        for field_name in positive_integer_fields:
            value = getattr(self, field_name)

            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer"
                )

        for field_name in (
            "random_seed",
            "num_workers",
        ):
            value = getattr(self, field_name)

            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{field_name} must be a nonnegative integer"
                )

        if self.device not in ("cpu", "mps", "cuda"):
            raise ValueError(
                "Device must be cpu, mps, or cuda"
            )

        positive_numeric_fields = (
            "learning_rate",
            "adam_epsilon",
            "maximum_gradient_norm",
        )

        for field_name in positive_numeric_fields:
            value = getattr(self, field_name)

            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{field_name} must be finite and positive"
                )

        nonnegative_numeric_fields = (
            "weight_decay",
            "early_stopping_minimum_improvement",
        )

        for field_name in nonnegative_numeric_fields:
            value = getattr(self, field_name)

            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"{field_name} must be finite and nonnegative"
                )

        for field_name in (
            "adam_beta1",
            "adam_beta2",
        ):
            value = getattr(self, field_name)

            if not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(
                    f"{field_name} must be in the interval [0, 1)"
                )

        for field_name in (
            "model_configuration_path",
            "loss_configuration_path",
            "checkpoint_directory",
            "report_directory",
        ):
            value = getattr(self, field_name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{field_name} must be a nonempty path"
                )

    @classmethod
    def from_json(
        cls,
        configuration_path: Path,
    ) -> "TrainingConfiguration":
        """Load and validate a persisted JSON configuration."""
        configuration = json.loads(
            configuration_path.read_text(encoding="utf-8")
        )

        if not isinstance(configuration, dict):
            raise ValueError(
                "Training configuration must be a JSON object"
            )

        return cls(**configuration)

    @property
    def adam_betas(self) -> tuple[float, float]:
        """Return AdamW exponential decay coefficients."""
        return self.adam_beta1, self.adam_beta2
