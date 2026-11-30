
"""Regression tests for autoregressive handwriting generation.

Controlled model outputs isolate generation behavior from
handwriting learning quality.
"""

from dataclasses import replace

import pytest
import torch

from handwriting_studio.character_tokenizer import (
    CharacterTokenizer,
)
from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.generation_engine import (
    HandwritingGenerator,
)
from handwriting_studio.handwriting_model import (
    HandwritingModel,
)
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(),
                reason="MPS device is unavailable",
            ),
        ),
    ]
)
def generator(
    request: pytest.FixtureRequest,
) -> HandwritingGenerator:
    """Construct a compact model with controlled predictions."""
    torch.manual_seed(42)

    tokenizer = CharacterTokenizer.fit([
        "Hello World",
        "AI Studio",
    ])

    configuration = HandwritingModelConfiguration(
        vocabulary_size=tokenizer.vocabulary_size,
        model_dimension=32,
        encoder_layers=1,
        decoder_layers=1,
        attention_heads=4,
        feedforward_dimension=64,
        dropout_probability=0.1,
        maximum_text_length=16,
        maximum_trajectory_length=32,
        mixture_components=3,
    )

    model = HandwritingModel(
        configuration
    ).to(request.param)

    # Use a fixed valid Gaussian mixture and negative termination
    # logits so that generation reaches its configured limit.
    with torch.no_grad():
        projection = (
            model.mixture_density_head.output_projection
        )

        projection.weight.zero_()
        projection.bias.zero_()

        projection.bias[-2] = -10.0
        projection.bias[-1] = -10.0

    return HandwritingGenerator(
        model=model,
        tokenizer=tokenizer,
    )


@pytest.fixture
def generation_configuration() -> GenerationConfiguration:
    """Return short generation settings for regression tests."""
    return GenerationConfiguration(
        random_seed=42,
        temperature=0.8,
        minimum_points=2,
        maximum_points=12,
    )


def test_generation_output_structure(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Verify generated trajectory structure and metadata."""
    result = generator.generate(
        "Hello",
        generation_configuration,
    )

    assert result.text == "Hello"
    assert result.number_of_points == 12
    assert result.trajectory_features.shape == (12, 4)

    assert (
        result.trajectory_features.dtype
        == torch.float32
    )

    assert (
        result.trajectory_features.device.type
        == "cpu"
    )

    assert torch.isfinite(
        result.trajectory_features
    ).all()

    assert not result.trajectory_features.requires_grad

    assert result.elapsed_seconds > 0
    assert result.points_per_second > 0

    assert torch.equal(
        result.trajectory_features[0, :2],
        torch.zeros(2),
    )


def test_maximum_length_termination(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Preserve incomplete status when the model does not terminate."""
    result = generator.generate(
        "Hello",
        generation_configuration,
    )

    assert not result.completed

    assert (
        result.termination_reason
        == "maximum_points_reached"
    )

    assert result.number_of_points == 12

    assert torch.all(
        result.trajectory_features[:, 3] == 0
    )


def test_natural_termination(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Respect minimum length and natural termination predictions."""
    with torch.no_grad():
        generator.model.mixture_density_head.output_projection.bias[
            -1
        ] = 10.0

    configuration = replace(
        generation_configuration,
        minimum_points=4,
    )

    result = generator.generate(
        "Hello",
        configuration,
    )

    assert result.completed
    assert result.termination_reason == "sequence_end"
    assert result.number_of_points == 4

    assert torch.all(
        result.trajectory_features[:-1, 3] == 0
    )

    assert torch.equal(
        result.trajectory_features[-1, 2:],
        torch.ones(2),
    )


def test_same_seed_reproducibility(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Generate identical controlled outputs with identical seeds."""
    first = generator.generate(
        "Hello",
        generation_configuration,
    )

    repeated = generator.generate(
        "Hello",
        generation_configuration,
    )

    assert torch.equal(
        first.trajectory_features,
        repeated.trajectory_features,
    )


def test_different_seed_variation(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Generate different movements using different seeds."""
    first = generator.generate(
        "Hello",
        generation_configuration,
    )

    alternative = generator.generate(
        "Hello",
        replace(
            generation_configuration,
            random_seed=43,
        ),
    )

    assert not torch.equal(
        first.trajectory_features,
        alternative.trajectory_features,
    )


def test_model_mode_restoration(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Restore the model's original training or evaluation mode."""
    generator.model.train()

    generator.generate(
        "Hello",
        generation_configuration,
    )

    assert generator.model.training

    generator.model.eval()

    generator.generate(
        "Hello",
        generation_configuration,
    )

    assert not generator.model.training


def test_model_parameters_preserved(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Ensure inference does not modify model parameters."""
    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in generator.model.named_parameters()
    }

    generator.generate(
        "Hello",
        generation_configuration,
    )

    for name, parameter in (
        generator.model.named_parameters()
    ):
        assert torch.equal(
            parameter.detach(),
            original_parameters[name],
        )

        assert parameter.grad is None


def test_global_random_state_preserved(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Preserve global random states during seeded generation."""
    initial_state = torch.get_rng_state().clone()

    initial_mps_state = None

    if generator.device.type == "mps":
        initial_mps_state = (
            torch.mps.get_rng_state().clone()
        )

    generator.generate(
        "Hello",
        generation_configuration,
    )

    assert torch.equal(
        initial_state,
        torch.get_rng_state(),
    )

    if initial_mps_state is not None:
        assert torch.equal(
            initial_mps_state,
            torch.mps.get_rng_state(),
        )


def test_autoregressive_feedback(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Verify encoder reuse and generated-point feedback."""
    encoder_calls = []
    decoder_prefixes = []

    def record_encoder(
        module: torch.nn.Module,
        arguments: tuple,
    ) -> None:
        """Record text encoder invocations."""
        encoder_calls.append(1)

    def record_decoder_input(
        module: torch.nn.Module,
        arguments: tuple,
    ) -> None:
        """Capture each trajectory prefix before projection."""
        decoder_prefixes.append(
            arguments[0].detach().cpu().clone()
        )

    encoder_handle = (
        generator.model.transformer.encoder
        .register_forward_pre_hook(record_encoder)
    )

    decoder_handle = (
        generator.model.transformer.trajectory_projection
        .register_forward_pre_hook(record_decoder_input)
    )

    try:
        result = generator.generate(
            "Hello",
            generation_configuration,
        )
    finally:
        encoder_handle.remove()
        decoder_handle.remove()

    assert len(encoder_calls) == 1

    assert (
        len(decoder_prefixes)
        == result.number_of_points
    )

    expected_start = torch.tensor([
        0.0, 0.0, 0.0, 0.0, 1.0
    ])

    for index, prefix in enumerate(decoder_prefixes):
        assert prefix.shape == (1, index + 1, 5)

        assert torch.equal(
            prefix[0, 0],
            expected_start,
        )

        assert torch.equal(
            prefix[0, 1:, :4],
            result.trajectory_features[:index],
        )

        assert torch.all(
            prefix[0, 1:, 4] == 0
        )


@pytest.mark.parametrize(
    "invalid_text",
    [
        "",
        "   ",
        "Hello @",
        "Hello\nWorld",
        "H" * 30,
    ],
)
def test_invalid_text_rejected(
    generator: HandwritingGenerator,
    invalid_text: str,
) -> None:
    """Reject empty, unsupported, or excessively long input."""
    with pytest.raises(ValueError):
        generator.validate_text(invalid_text)


def test_generation_capacity_rejected(
    generator: HandwritingGenerator,
    generation_configuration: GenerationConfiguration,
) -> None:
    """Reject generation beyond the model's positional capacity."""
    configuration = replace(
        generation_configuration,
        maximum_points=33,
    )

    with pytest.raises(
        ValueError,
        match="trajectory capacity",
    ):
        generator.generate(
            "Hello",
            configuration,
        )


def test_incompatible_tokenizer_rejected(
    generator: HandwritingGenerator,
) -> None:
    """Reject incompatible tokenizer vocabulary dimensions."""
    incompatible_tokenizer = (
        CharacterTokenizer.fit(["abc"])
    )

    with pytest.raises(
        ValueError,
        match="vocabulary",
    ):
        HandwritingGenerator(
            model=generator.model,
            tokenizer=incompatible_tokenizer,
        )
