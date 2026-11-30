
"""Train and validate the conditional handwriting generation model.

Supports fresh training, epoch-level resumption, bounded pilot
execution, validation-based checkpoint selection, and persistent
aggregate training reports.
"""

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from handwriting_studio.checkpoint_management import (
    calculate_configuration_fingerprint,
    load_training_checkpoint,
    save_checkpoint,
)
from handwriting_studio.data_pipeline import (
    DataLoaderConfiguration,
    create_data_loader,
)
from handwriting_studio.handwriting_model import HandwritingModel
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)
from handwriting_studio.model_selection import ModelSelectionState
from handwriting_studio.training_configuration import (
    TrainingConfiguration,
)
from handwriting_studio.training_engine import (
    create_optimizer,
    execute_epoch,
    resolve_training_device,
)
from handwriting_studio.trajectory_loss import (
    TrajectoryLoss,
    TrajectoryLossConfiguration,
)


DEFAULT_CONFIGURATION_PATH = Path(
    "configs/training_baseline.json"
)


def parse_arguments() -> argparse.Namespace:
    """Parse training execution and resumption options."""
    parser = argparse.ArgumentParser(
        description="Train the handwriting generation model."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIGURATION_PATH,
        help="Training configuration JSON file.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a previously completed training epoch.",
    )

    parser.add_argument(
        "--epochs-this-run",
        type=int,
        default=None,
        help="Maximum additional epochs in this execution.",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Execute bounded training in separate pilot directories.",
    )

    parser.add_argument(
        "--training-batches",
        type=int,
        default=None,
        help="Maximum training batches per pilot epoch.",
    )

    parser.add_argument(
        "--validation-batches",
        type=int,
        default=None,
        help="Maximum validation batches per pilot epoch.",
    )

    arguments = parser.parse_args()

    for field_name in (
        "epochs_this_run",
        "training_batches",
        "validation_batches",
    ):
        value = getattr(arguments, field_name)

        if value is not None and value <= 0:
            parser.error(
                f"{field_name} must be positive."
            )

    if arguments.pilot:
        if arguments.training_batches is None:
            arguments.training_batches = 20

        if arguments.validation_batches is None:
            arguments.validation_batches = 5

        if arguments.epochs_this_run is None:
            arguments.epochs_this_run = 1

    elif (
        arguments.training_batches is not None
        or arguments.validation_batches is not None
    ):
        parser.error(
            "Batch limits require --pilot."
        )

    return arguments


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON configuration object."""
    content = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(content, dict):
        raise ValueError(
            f"Expected a JSON object: {path}"
        )

    return content


def write_training_report(
    destination: Path,
    report: dict[str, Any],
) -> None:
    """Atomically persist a JSON-compatible training report."""
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    serialized_report = json.dumps(
        report,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
        ) as report_file:
            report_file.write(serialized_report)

        os.replace(
            temporary_path,
            destination,
        )
    finally:
        temporary_path.unlink(missing_ok=True)


def build_provenance(
    configuration_path: Path,
    configuration: TrainingConfiguration,
    arguments: argparse.Namespace,
) -> dict[str, Any]:
    """Identify configuration, dataset, and execution dependencies."""
    configuration_paths = {
        "training_configuration":
            configuration_path,
        "model_configuration":
            Path(configuration.model_configuration_path),
        "loss_configuration":
            Path(configuration.loss_configuration_path),
        "tokenizer_configuration":
            Path("configs/tokenizer.json"),
        "normalization_configuration":
            Path("configs/normalization.json"),
        "data_preparation_report":
            Path(
                "reports/training_data_preparation/summary.json"
            ),
    }

    return {
        "fingerprints": {
            name: calculate_configuration_fingerprint(path)
            for name, path in configuration_paths.items()
        },
        "execution_mode": (
            "pilot" if arguments.pilot else "full_training"
        ),
        "maximum_training_batches":
            arguments.training_batches,
        "maximum_validation_batches":
            arguments.validation_batches,
        "pytorch_version": str(torch.__version__),
    }


def select_resume_checkpoint(
    checkpoint_directory: Path,
    expected_provenance: dict[str, Any],
    device: torch.device,
) -> Path:
    """Select the newest compatible completed-epoch checkpoint.

    Both checkpoint files are inspected because training may have
    been interrupted after saving the best checkpoint but before
    replacing the latest checkpoint.
    """
    candidates: list[tuple[int, Path]] = []

    for filename in ("best.pt", "latest.pt"):
        checkpoint_path = checkpoint_directory / filename

        if not checkpoint_path.exists():
            continue

        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if payload["provenance"] != expected_provenance:
            raise ValueError(
                f"Incompatible checkpoint: {checkpoint_path}"
            )

        if payload["training_device"] != str(device):
            raise ValueError(
                f"Incompatible checkpoint device: {checkpoint_path}"
            )

        completed_epochs = int(
            payload["selection_state"]["completed_epochs"]
        )

        candidates.append(
            (completed_epochs, checkpoint_path)
        )

    if not candidates:
        raise FileNotFoundError(
            "No checkpoint is available for resumption."
        )

    # Prefer latest.pt when completed epoch numbers are identical.
    return max(
        candidates,
        key=lambda candidate: (
            candidate[0],
            candidate[1].name == "latest.pt",
        ),
    )[1]


def print_epoch_summary(
    record: dict[str, Any],
    selection: ModelSelectionState,
) -> None:
    """Display the completed epoch's primary performance metrics."""
    training = record["training"]
    validation = record["validation"]

    print(f"\n=== EPOCH {record['epoch']} SUMMARY ===")

    print(
        "Training loss:",
        f"{training['total_loss']:.6f}",
    )

    print(
        "Validation loss:",
        f"{validation['total_loss']:.6f}",
    )

    print(
        "Validation coordinate NLL:",
        f"{validation['coordinate_loss']:.6f}",
    )

    print(
        "Validation stroke F1:",
        f"{validation['stroke_end_metrics']['f1_score']:.6f}",
    )

    print(
        "Validation sequence F1:",
        f"{validation['sequence_end_metrics']['f1_score']:.6f}",
    )

    print(
        "Best epoch:",
        selection.best_epoch,
    )

    print(
        "Best validation loss:",
        f"{selection.best_validation_loss:.6f}",
    )

    print(
        "Early stopping counter:",
        selection.epochs_without_improvement,
    )

    print(
        "Training samples per second:",
        f"{training['samples_per_second']:.2f}",
    )


def main() -> None:
    """Execute the configured multi-epoch training workflow."""
    arguments = parse_arguments()

    configuration = TrainingConfiguration.from_json(
        arguments.config
    )

    model_configuration = HandwritingModelConfiguration(
        **read_json(
            Path(configuration.model_configuration_path)
        )
    )

    loss_configuration = TrajectoryLossConfiguration(
        **read_json(
            Path(configuration.loss_configuration_path)
        )
    )

    device = resolve_training_device(configuration)

    checkpoint_directory = Path(
        configuration.checkpoint_directory
    )

    report_directory = Path(
        configuration.report_directory
    )

    if arguments.pilot:
        checkpoint_directory = (
            checkpoint_directory.parent
            / f"{checkpoint_directory.name}_pilot"
        )

        report_directory = (
            report_directory.parent
            / f"{report_directory.name}_pilot"
        )

    latest_checkpoint_path = (
        checkpoint_directory / "latest.pt"
    )

    best_checkpoint_path = (
        checkpoint_directory / "best.pt"
    )

    report_path = report_directory / "summary.json"

    provenance = build_provenance(
        configuration_path=arguments.config,
        configuration=configuration,
        arguments=arguments,
    )

    if not arguments.resume and any(
        path.exists()
        for path in (
            latest_checkpoint_path,
            best_checkpoint_path,
            report_path,
        )
    ):
        raise FileExistsError(
            "Existing training artifacts found. "
            "Use --resume or select new output directories."
        )

    torch.manual_seed(configuration.random_seed)

    model = HandwritingModel(
        model_configuration
    ).to(device)

    loss_function = TrajectoryLoss(
        loss_configuration
    ).to(device)

    optimizer = create_optimizer(
        model,
        configuration,
    )

    loader_configuration = DataLoaderConfiguration(
        batch_size=configuration.batch_size,
        bucket_size_multiplier=(
            configuration.bucket_size_multiplier
        ),
        random_seed=configuration.random_seed,
        num_workers=configuration.num_workers,
    )

    training_pipeline = create_data_loader(
        "training",
        configuration=loader_configuration,
    )

    validation_pipeline = create_data_loader(
        "validation",
        configuration=loader_configuration,
    )

    selection = ModelSelectionState()

    training_history: list[dict[str, Any]] = []

    if arguments.resume:
        resume_checkpoint_path = select_resume_checkpoint(
            checkpoint_directory=checkpoint_directory,
            expected_provenance=provenance,
            device=device,
        )

        selection, training_history = (
            load_training_checkpoint(
                checkpoint_path=resume_checkpoint_path,
                model=model,
                optimizer=optimizer,
                expected_provenance=provenance,
                device=device,
            )
        )

        print(
            "Resumed from:",
            resume_checkpoint_path,
        )

        print(
            "Completed epochs:",
            selection.completed_epochs,
        )

    starting_epoch = selection.completed_epochs

    ending_epoch = configuration.number_of_epochs

    if arguments.epochs_this_run is not None:
        ending_epoch = min(
            ending_epoch,
            starting_epoch + arguments.epochs_this_run,
        )

    stopped_early = (
        selection.epochs_without_improvement
        >= configuration.early_stopping_patience
    )

    print("\n=== TRAINING EXECUTION ===")
    print("Execution mode:", provenance["execution_mode"])
    print("Device:", device)
    print("Completed epochs:", starting_epoch)
    print("Session epoch limit:", ending_epoch)
    print("Checkpoint directory:", checkpoint_directory)
    print("Report directory:", report_directory)

    def persist_report(status: str) -> None:
        """Persist aggregate metrics and model selection state."""
        write_training_report(
            destination=report_path,
            report={
                "experiment": "handwriting_model_training",
                "execution_mode": provenance["execution_mode"],
                "status": status,
                "training_configuration": asdict(configuration),
                "model_configuration": asdict(model_configuration),
                "loss_configuration": asdict(loss_configuration),
                "provenance": provenance,
                "selection_state": asdict(selection),
                "training_history": training_history,
                "checkpoint_paths": {
                    "latest": str(latest_checkpoint_path),
                    "best": str(best_checkpoint_path),
                },
            },
        )

    for epoch in range(
        starting_epoch,
        ending_epoch,
    ):
        if stopped_early:
            break

        training_summary = execute_epoch(
            model=model,
            loss_function=loss_function,
            pipeline=training_pipeline,
            configuration=configuration,
            device=device,
            mode="training",
            epoch=epoch,
            optimizer=optimizer,
            maximum_batches=arguments.training_batches,
        )

        validation_summary = execute_epoch(
            model=model,
            loss_function=loss_function,
            pipeline=validation_pipeline,
            configuration=configuration,
            device=device,
            mode="validation",
            epoch=epoch,
            maximum_batches=arguments.validation_batches,
        )

        is_best_model, stopped_early = selection.update(
            epoch=epoch + 1,
            validation_loss=float(
                validation_summary["total_loss"]
            ),
            patience=configuration.early_stopping_patience,
            minimum_improvement=(
                configuration.early_stopping_minimum_improvement
            ),
        )

        record = {
            "epoch": epoch + 1,
            "training": training_summary,
            "validation": validation_summary,
            "is_best_model": is_best_model,
            "early_stopping_counter": (
                selection.epochs_without_improvement
            ),
        }

        training_history.append(record)

        # Save an improved checkpoint first. If interrupted
        # before saving latest.pt, the improved checkpoint
        # still contains complete epoch-level training state.
        if is_best_model:
            save_checkpoint(
                destination=best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                selection_state=selection,
                training_history=training_history,
                provenance=provenance,
                device=device,
            )

        save_checkpoint(
            destination=latest_checkpoint_path,
            model=model,
            optimizer=optimizer,
            selection_state=selection,
            training_history=training_history,
            provenance=provenance,
            device=device,
        )

        persist_report("in_progress")

        print_epoch_summary(
            record,
            selection,
        )

    if stopped_early:
        status = "early_stopped"

    elif (
        selection.completed_epochs
        >= configuration.number_of_epochs
    ):
        status = "completed"

    else:
        status = "session_completed"

    persist_report(status)

    print("\n=== TRAINING RESULT ===")
    print("Status:", status)
    print("Completed epochs:", selection.completed_epochs)
    print("Best epoch:", selection.best_epoch)
    print("Best validation loss:", selection.best_validation_loss)
    print("Latest checkpoint:", latest_checkpoint_path)
    print("Best checkpoint:", best_checkpoint_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
