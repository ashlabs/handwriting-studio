
"""Load trained handwriting models and compatible inference settings."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from handwriting_studio.character_tokenizer import CharacterTokenizer
from handwriting_studio.checkpoint_management import (
    calculate_configuration_fingerprint,
)
from handwriting_studio.generation_engine import HandwritingGenerator
from handwriting_studio.handwriting_model import HandwritingModel
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
)


@dataclass(frozen=True)
class InferenceResources:
    """Model and preprocessing resources required for generation."""

    generator: HandwritingGenerator
    normalization: NormalizationParameters
    checkpoint_path: Path
    checkpoint_epoch: int
    validation_loss: float
    execution_mode: str


def load_inference_resources(
    checkpoint_path: Path,
    project_root: Path = Path("."),
    device: str = "mps",
) -> InferenceResources:
    """Load a trained model and verify inference configuration provenance."""
    execution_device = torch.device(device)

    if (
        execution_device.type == "mps"
        and not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS device is unavailable")

    if (
        execution_device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA device is unavailable")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["format_version"] != 1:
        raise ValueError(
            "Unsupported checkpoint format version"
        )

    configuration_paths = {
        "model_configuration":
            project_root / "configs/model_baseline.json",
        "tokenizer_configuration":
            project_root / "configs/tokenizer.json",
        "normalization_configuration":
            project_root / "configs/normalization.json",
    }

    expected_fingerprints = (
        checkpoint["provenance"]["fingerprints"]
    )

    for name, path in configuration_paths.items():
        actual_fingerprint = (
            calculate_configuration_fingerprint(path)
        )

        if actual_fingerprint != expected_fingerprints[name]:
            raise ValueError(
                f"Incompatible inference configuration: {name}"
            )

    model_configuration = HandwritingModelConfiguration(
        **json.loads(
            configuration_paths[
                "model_configuration"
            ].read_text(encoding="utf-8")
        )
    )

    tokenizer_configuration = json.loads(
        configuration_paths[
            "tokenizer_configuration"
        ].read_text(encoding="utf-8")
    )

    tokenizer = CharacterTokenizer(
        characters=tuple(
            tokenizer_configuration["characters"]
        )
    )

    if dict(tokenizer.character_to_token) != (
        tokenizer_configuration["character_to_token"]
    ):
        raise ValueError(
            "Tokenizer character mapping is inconsistent"
        )

    normalization_configuration = json.loads(
        configuration_paths[
            "normalization_configuration"
        ].read_text(encoding="utf-8")
    )

    normalization = NormalizationParameters(
        shared_scale=normalization_configuration[
            "shared_scale"
        ]
    )

    model = HandwritingModel(model_configuration)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(execution_device)
    model.eval()

    if not all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    ):
        raise FloatingPointError(
            "Checkpoint contains nonfinite model parameters"
        )

    generator = HandwritingGenerator(
        model=model,
        tokenizer=tokenizer,
    )

    selection_state = checkpoint["selection_state"]

    checkpoint_epoch = selection_state["completed_epochs"]

    validation_loss = checkpoint["training_history"][
        checkpoint_epoch - 1
    ]["validation"]["total_loss"]

    return InferenceResources(
        generator=generator,
        normalization=normalization,
        checkpoint_path=checkpoint_path,
        checkpoint_epoch=checkpoint_epoch,
        validation_loss=validation_loss,
        execution_mode=checkpoint["provenance"][
            "execution_mode"
        ],
    )
