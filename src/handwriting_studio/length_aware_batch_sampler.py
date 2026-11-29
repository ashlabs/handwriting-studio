
"""Length-aware batch sampling for variable-length handwriting sequences.

Sample indices are randomized, grouped into temporary buckets,
and sorted by trajectory length within each bucket.

Batches are then randomized to preserve stochastic training order
while reducing padding overhead.
"""

import math
import random
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler


class LengthAwareBatchSampler(Sampler[list[int]]):
    """Generate reproducible batches of similar-length trajectories.

    Each sample is included exactly once per epoch unless incomplete
    batches are explicitly dropped.

    Randomization is controlled by a local generator using the
    configured seed and current epoch.
    """

    def __init__(
        self,
        sequence_lengths: Sequence[int],
        batch_size: int,
        bucket_size_multiplier: int = 100,
        random_seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        """Initialize length-aware batch sampling.

        Args:
            sequence_lengths: Trajectory length for each sample.
            batch_size: Maximum number of samples per batch.
            bucket_size_multiplier: Number of batches represented
                within each temporary sorting bucket.
            random_seed: Seed controlling sample and batch ordering.
            drop_last: Exclude the final incomplete batch.

        Raises:
            ValueError: If sequence lengths or sampling parameters
                are invalid.
        """
        if len(sequence_lengths) == 0:
            raise ValueError(
                "Sequence lengths must not be empty"
            )

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive"
            )

        if bucket_size_multiplier <= 0:
            raise ValueError(
                "Bucket size multiplier must be positive"
            )

        if any(
            length <= 0
            for length in sequence_lengths
        ):
            raise ValueError(
                "Sequence lengths must be positive"
            )

        self.sequence_lengths = tuple(
            int(length)
            for length in sequence_lengths
        )

        self.batch_size = batch_size
        self.bucket_size_multiplier = bucket_size_multiplier
        self.random_seed = random_seed
        self.drop_last = drop_last

        self.bucket_size = (
            batch_size * bucket_size_multiplier
        )

        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to determine sample ordering."""
        if epoch < 0:
            raise ValueError(
                "Epoch must be nonnegative"
            )

        self.epoch = epoch

    def __len__(self) -> int:
        """Return the number of batches in an epoch."""
        number_of_samples = len(
            self.sequence_lengths
        )

        if self.drop_last:
            return (
                number_of_samples
                // self.batch_size
            )

        return math.ceil(
            number_of_samples
            / self.batch_size
        )

    def __iter__(self) -> Iterator[list[int]]:
        """Generate randomized batches of similar-length samples."""
        random_generator = random.Random(
            self.random_seed + self.epoch
        )

        sample_indices = list(
            range(len(self.sequence_lengths))
        )

        random_generator.shuffle(
            sample_indices
        )

        batches: list[list[int]] = []

        for bucket_start in range(
            0,
            len(sample_indices),
            self.bucket_size,
        ):
            bucket = sample_indices[
                bucket_start:
                bucket_start + self.bucket_size
            ]

            # Group samples with similar trajectory lengths.
            bucket.sort(
                key=lambda sample_index:
                    self.sequence_lengths[sample_index]
            )

            for batch_start in range(
                0,
                len(bucket),
                self.batch_size,
            ):
                batch = bucket[
                    batch_start:
                    batch_start + self.batch_size
                ]

                if (
                    self.drop_last
                    and len(batch) < self.batch_size
                ):
                    continue

                # Avoid imposing a fixed length ordering
                # within individual batches.
                random_generator.shuffle(batch)

                batches.append(batch)

        # Prevent training from progressing systematically
        # from shorter to longer trajectories.
        random_generator.shuffle(batches)

        yield from batches
