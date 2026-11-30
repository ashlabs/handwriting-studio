
"""Point-weighted metrics for handwriting model training.

Loss components are aggregated using their applicable trajectory
point counts. Termination metrics are calculated from accumulated
confusion counts rather than averaged batch-level scores.
"""

from dataclasses import dataclass

import torch

from handwriting_studio.mixture_density_head import (
    TrajectoryDistribution,
)
from handwriting_studio.trajectory_loss import (
    TrajectoryLossConfiguration,
    TrajectoryLossResult,
)


@dataclass
class BinaryClassificationMetrics:
    """Accumulated binary classification confusion counts."""

    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0

    def update(
        self,
        probabilities: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        threshold: float = 0.5,
    ) -> None:
        """Accumulate confusion counts over valid positions."""
        predictions = probabilities >= threshold
        positive_targets = targets == 1

        counts = torch.stack([
            (
                predictions
                & positive_targets
                & valid_mask
            ).sum(),
            (
                predictions
                & ~positive_targets
                & valid_mask
            ).sum(),
            (
                ~predictions
                & ~positive_targets
                & valid_mask
            ).sum(),
            (
                ~predictions
                & positive_targets
                & valid_mask
            ).sum(),
        ]).detach().cpu().tolist()

        self.true_positives += int(counts[0])
        self.false_positives += int(counts[1])
        self.true_negatives += int(counts[2])
        self.false_negatives += int(counts[3])

    def summarize(self) -> dict[str, int | float]:
        """Calculate precision, recall, and F1 from total counts."""
        predicted_positives = (
            self.true_positives + self.false_positives
        )

        actual_positives = (
            self.true_positives + self.false_negatives
        )

        precision = (
            self.true_positives / predicted_positives
            if predicted_positives
            else 0.0
        )

        recall = (
            self.true_positives / actual_positives
            if actual_positives
            else 0.0
        )

        f1_score = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
        }


class EpochMetrics:
    """Accumulate losses and diagnostics across an entire epoch."""

    def __init__(
        self,
        loss_configuration: TrajectoryLossConfiguration,
        minimum_log_standard_deviation: float,
        maximum_log_standard_deviation: float,
    ) -> None:
        """Initialize independent accumulators for epoch metrics."""
        self.loss_configuration = loss_configuration

        self.minimum_log_standard_deviation = (
            minimum_log_standard_deviation
        )

        self.maximum_log_standard_deviation = (
            maximum_log_standard_deviation
        )

        self.batch_count = 0
        self.sample_count = 0

        self.coordinate_point_count = 0
        self.termination_point_count = 0

        self.coordinate_loss_sum = 0.0
        self.stroke_end_loss_sum = 0.0
        self.sequence_end_loss_sum = 0.0

        self.stroke_end_metrics = BinaryClassificationMetrics()
        self.sequence_end_metrics = BinaryClassificationMetrics()

        self.standard_deviation_count = 0
        self.standard_deviation_sum = 0.0
        self.minimum_standard_deviation = float("inf")
        self.maximum_standard_deviation = 0.0

        self.lower_bound_count = 0
        self.upper_bound_count = 0

        self.gradient_norm_sum = 0.0
        self.maximum_gradient_norm = 0.0
        self.gradient_step_count = 0
        self.clipped_gradient_step_count = 0

    @torch.no_grad()
    def update(
        self,
        loss_result: TrajectoryLossResult,
        distribution: TrajectoryDistribution,
        trajectory_targets: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
        gradient_norm: float | None = None,
        gradient_clipping_threshold: float = 1.0,
    ) -> None:
        """Accumulate metrics for one training or validation batch."""
        coordinate_count = int(
            loss_result.coordinate_point_count.item()
        )

        termination_count = int(
            loss_result.termination_point_count.item()
        )

        self.batch_count += 1
        self.sample_count += trajectory_targets.shape[0]

        self.coordinate_point_count += coordinate_count
        self.termination_point_count += termination_count

        self.coordinate_loss_sum += (
            loss_result.coordinate_loss.item()
            * coordinate_count
        )

        self.stroke_end_loss_sum += (
            loss_result.stroke_end_loss.item()
            * termination_count
        )

        self.sequence_end_loss_sum += (
            loss_result.sequence_end_loss.item()
            * termination_count
        )

        valid_mask = ~trajectory_padding_mask

        self.stroke_end_metrics.update(
            probabilities=distribution.stroke_end_probabilities,
            targets=trajectory_targets[..., 2],
            valid_mask=valid_mask,
        )

        self.sequence_end_metrics.update(
            probabilities=distribution.sequence_end_probabilities,
            targets=trajectory_targets[..., 3],
            valid_mask=valid_mask,
        )

        # Gaussian diagnostics exclude padding and the deterministic
        # initial coordinate displacement.
        coordinate_mask = valid_mask.clone()
        coordinate_mask[:, 0] = False

        log_deviations = (
            distribution.coordinate_log_standard_deviations[
                coordinate_mask
            ]
        )

        standard_deviations = log_deviations.exp()

        if standard_deviations.numel() > 0:
            self.standard_deviation_count += (
                standard_deviations.numel()
            )

            self.standard_deviation_sum += (
                standard_deviations.sum().item()
            )

            self.minimum_standard_deviation = min(
                self.minimum_standard_deviation,
                standard_deviations.min().item(),
            )

            self.maximum_standard_deviation = max(
                self.maximum_standard_deviation,
                standard_deviations.max().item(),
            )

            self.lower_bound_count += int(
                (
                    log_deviations
                    <= self.minimum_log_standard_deviation
                ).sum().item()
            )

            self.upper_bound_count += int(
                (
                    log_deviations
                    >= self.maximum_log_standard_deviation
                ).sum().item()
            )

        if gradient_norm is not None:
            self.gradient_step_count += 1
            self.gradient_norm_sum += gradient_norm

            self.maximum_gradient_norm = max(
                self.maximum_gradient_norm,
                gradient_norm,
            )

            if gradient_norm > gradient_clipping_threshold:
                self.clipped_gradient_step_count += 1

    def summarize(self) -> dict[str, object]:
        """Return JSON-compatible epoch metrics."""
        if (
            self.batch_count == 0
            or self.coordinate_point_count == 0
            or self.termination_point_count == 0
            or self.standard_deviation_count == 0
        ):
            raise ValueError(
                "Cannot summarize an empty epoch"
            )

        coordinate_loss = (
            self.coordinate_loss_sum
            / self.coordinate_point_count
        )

        stroke_end_loss = (
            self.stroke_end_loss_sum
            / self.termination_point_count
        )

        sequence_end_loss = (
            self.sequence_end_loss_sum
            / self.termination_point_count
        )

        total_loss = (
            self.loss_configuration.coordinate_loss_weight
            * coordinate_loss
            + self.loss_configuration.stroke_end_loss_weight
            * stroke_end_loss
            + self.loss_configuration.sequence_end_loss_weight
            * sequence_end_loss
        )

        gradient_metrics = None

        if self.gradient_step_count:
            gradient_metrics = {
                "step_count": self.gradient_step_count,
                "mean_gradient_norm": (
                    self.gradient_norm_sum
                    / self.gradient_step_count
                ),
                "maximum_gradient_norm": (
                    self.maximum_gradient_norm
                ),
                "clipped_step_count": (
                    self.clipped_gradient_step_count
                ),
                "clipped_step_fraction": (
                    self.clipped_gradient_step_count
                    / self.gradient_step_count
                ),
            }

        return {
            "batch_count": self.batch_count,
            "sample_count": self.sample_count,
            "coordinate_point_count": (
                self.coordinate_point_count
            ),
            "termination_point_count": (
                self.termination_point_count
            ),
            "total_loss": total_loss,
            "coordinate_loss": coordinate_loss,
            "stroke_end_loss": stroke_end_loss,
            "sequence_end_loss": sequence_end_loss,
            "stroke_end_metrics": (
                self.stroke_end_metrics.summarize()
            ),
            "sequence_end_metrics": (
                self.sequence_end_metrics.summarize()
            ),
            "gaussian_scale_metrics": {
                "parameter_count": (
                    self.standard_deviation_count
                ),
                "minimum_standard_deviation": (
                    self.minimum_standard_deviation
                ),
                "maximum_standard_deviation": (
                    self.maximum_standard_deviation
                ),
                "mean_standard_deviation": (
                    self.standard_deviation_sum
                    / self.standard_deviation_count
                ),
                "lower_bound_fraction": (
                    self.lower_bound_count
                    / self.standard_deviation_count
                ),
                "upper_bound_fraction": (
                    self.upper_bound_count
                    / self.standard_deviation_count
                ),
            },
            "gradient_metrics": gradient_metrics,
        }
