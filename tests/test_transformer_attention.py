
"""Behavioral attention tests for the handwriting Transformer.

Controlled inputs verify causal isolation, text conditioning,
padding isolation, prefix consistency, and sample independence.

Tests execute without requiring access to the BRUSH dataset.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
import torch

from handwriting_studio.handwriting_transformer import (
    HandwritingTransformer,
)
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)


@dataclass(frozen=True)
class AttentionTestInputs:
    """Controlled inputs for behavioral attention validation."""

    text_tokens: torch.Tensor
    decoder_inputs: torch.Tensor
    text_padding_mask: torch.Tensor
    trajectory_padding_mask: torch.Tensor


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
def device(request: pytest.FixtureRequest) -> str:
    """Evaluate attention behavior on supported devices."""
    return request.param


@pytest.fixture
def model(
    device: str,
) -> Iterator[HandwritingTransformer]:
    """Create a deterministic, compact Transformer for testing."""
    torch.manual_seed(42)

    configuration = HandwritingModelConfiguration(
        vocabulary_size=16,
        model_dimension=32,
        encoder_layers=2,
        decoder_layers=2,
        attention_heads=4,
        feedforward_dimension=64,
        dropout_probability=0.0,
        maximum_text_length=16,
        maximum_trajectory_length=32,
        mixture_components=3,
    )

    transformer = HandwritingTransformer(
        configuration=configuration,
    ).to(device)

    transformer.eval()

    with torch.no_grad():
        yield transformer


@pytest.fixture
def inputs(device: str) -> AttentionTestInputs:
    """Construct two text-conditioned trajectory input sequences."""
    text_tokens = torch.tensor(
        [
            [1, 3, 4, 5, 2, 0, 0],
            [1, 6, 7, 8, 9, 2, 0],
        ],
        dtype=torch.int64,
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(42)

    decoder_inputs = torch.zeros(
        (2, 10, 5),
        dtype=torch.float32,
    )

    decoder_inputs[:, 0, 4] = 1.0

    decoder_inputs[:, 1:, :2] = torch.randn(
        (2, 9, 2),
        generator=generator,
    )

    decoder_inputs[:, 3, 2] = 1.0
    decoder_inputs[:, 6, 2] = 1.0

    trajectory_padding_mask = torch.tensor(
        [
            [
                False, False, False, False, False,
                False, False, False, True, True,
            ],
            [
                False, False, False, False, False,
                False, False, False, False, True,
            ],
        ],
        dtype=torch.bool,
    )

    decoder_inputs[
        trajectory_padding_mask
    ] = 0.0

    return AttentionTestInputs(
        text_tokens=text_tokens.to(device),
        decoder_inputs=decoder_inputs.to(device),
        text_padding_mask=(
            text_tokens == 0
        ).to(device),
        trajectory_padding_mask=(
            trajectory_padding_mask.to(device)
        ),
    )


def execute_model(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> torch.Tensor:
    """Execute the Transformer using controlled test inputs."""
    return model(
        text_tokens=inputs.text_tokens,
        decoder_inputs=inputs.decoder_inputs,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            inputs.trajectory_padding_mask
        ),
    )


def assert_representations_match(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    """Verify numerical agreement across equivalent computations."""
    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-4,
        atol=1e-5,
    )


def assert_representations_differ(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    """Verify a measurable change in contextual representations."""
    maximum_difference = (
        actual - expected
    ).abs().max().item()

    assert maximum_difference > 1e-3


def test_future_decoder_inputs_are_isolated(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> None:
    """Prevent future trajectory inputs from affecting prior outputs."""
    original_output = execute_model(
        model,
        inputs,
    )

    modified_decoder_inputs = (
        inputs.decoder_inputs.clone()
    )

    boundary = 4

    modified_decoder_inputs[
        :, boundary:, :2
    ] += 10.0

    modified_inputs = AttentionTestInputs(
        text_tokens=inputs.text_tokens,
        decoder_inputs=modified_decoder_inputs,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            inputs.trajectory_padding_mask
        ),
    )

    modified_output = execute_model(
        model,
        modified_inputs,
    )

    assert_representations_match(
        modified_output[:, :boundary],
        original_output[:, :boundary],
    )

    assert_representations_differ(
        modified_output[:, boundary:7],
        original_output[:, boundary:7],
    )


def test_historical_inputs_influence_later_outputs(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> None:
    """Allow earlier decoder inputs to influence later positions."""
    original_output = execute_model(
        model,
        inputs,
    )

    modified_decoder_inputs = (
        inputs.decoder_inputs.clone()
    )

    modified_decoder_inputs[:, 2, :2] += 5.0

    modified_inputs = AttentionTestInputs(
        text_tokens=inputs.text_tokens,
        decoder_inputs=modified_decoder_inputs,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            inputs.trajectory_padding_mask
        ),
    )

    modified_output = execute_model(
        model,
        modified_inputs,
    )

    assert_representations_match(
        modified_output[:, :2],
        original_output[:, :2],
    )

    assert_representations_differ(
        modified_output[:, 3:7],
        original_output[:, 3:7],
    )


def test_text_conditioning_influences_decoder(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> None:
    """Verify that changing text influences trajectory representations."""
    original_output = execute_model(
        model,
        inputs,
    )

    modified_text_tokens = (
        inputs.text_tokens.clone()
    )

    modified_text_tokens[:, 2] = 12

    modified_inputs = AttentionTestInputs(
        text_tokens=modified_text_tokens,
        decoder_inputs=inputs.decoder_inputs,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            inputs.trajectory_padding_mask
        ),
    )

    modified_output = execute_model(
        model,
        modified_inputs,
    )

    valid_positions = (
        ~inputs.trajectory_padding_mask
    )

    assert_representations_differ(
        modified_output[valid_positions],
        original_output[valid_positions],
    )


def test_encoder_padding_isolation(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> None:
    """Prevent masked text positions from affecting valid encoder outputs."""
    original_memory = model.encode_text(
        text_tokens=inputs.text_tokens,
        text_padding_mask=inputs.text_padding_mask,
    )

    modified_text_tokens = (
        inputs.text_tokens.clone()
    )

    modified_text_tokens[
        inputs.text_padding_mask
    ] = 13

    modified_memory = model.encode_text(
        text_tokens=modified_text_tokens,
        text_padding_mask=inputs.text_padding_mask,
    )

    valid_text_positions = (
        ~inputs.text_padding_mask
    )

    assert_representations_match(
        modified_memory[valid_text_positions],
        original_memory[valid_text_positions],
    )


def test_cross_attention_padding_isolation(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> None:
    """Prevent padded encoder memory from influencing valid decoder outputs."""
    encoder_memory = model.encode_text(
        text_tokens=inputs.text_tokens,
        text_padding_mask=inputs.text_padding_mask,
    )

    original_output = model.decode_trajectory(
        decoder_inputs=inputs.decoder_inputs,
        encoder_memory=encoder_memory,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            inputs.trajectory_padding_mask
        ),
    )

    modified_memory = encoder_memory.clone()

    modified_memory[
        inputs.text_padding_mask
    ] += 100.0

    modified_output = model.decode_trajectory(
        decoder_inputs=inputs.decoder_inputs,
        encoder_memory=modified_memory,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            inputs.trajectory_padding_mask
        ),
    )

    valid_positions = (
        ~inputs.trajectory_padding_mask
    )

    assert_representations_match(
        modified_output[valid_positions],
        original_output[valid_positions],
    )


def test_decoder_padding_isolation(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> None:
    """Prevent masked decoder keys from influencing later valid outputs.

    An internal masked position is introduced deliberately to
    distinguish padding-mask behavior from causal-mask behavior.
    """
    internal_padding_mask = (
        inputs.trajectory_padding_mask.clone()
    )

    internal_padding_mask[:, 3] = True

    original_inputs = AttentionTestInputs(
        text_tokens=inputs.text_tokens,
        decoder_inputs=inputs.decoder_inputs,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            internal_padding_mask
        ),
    )

    original_output = execute_model(
        model,
        original_inputs,
    )

    modified_decoder_inputs = (
        inputs.decoder_inputs.clone()
    )

    modified_decoder_inputs[
        internal_padding_mask, :  # Masked positions.
    ] += 100.0

    modified_inputs = AttentionTestInputs(
        text_tokens=inputs.text_tokens,
        decoder_inputs=modified_decoder_inputs,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            internal_padding_mask
        ),
    )

    modified_output = execute_model(
        model,
        modified_inputs,
    )

    valid_positions = ~internal_padding_mask

    assert_representations_match(
        modified_output[valid_positions],
        original_output[valid_positions],
    )


def test_prefix_consistency(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> None:
    """Preserve prefix representations when future inputs are absent."""
    complete_output = execute_model(
        model,
        inputs,
    )

    prefix_length = 5

    prefix_inputs = AttentionTestInputs(
        text_tokens=inputs.text_tokens,
        decoder_inputs=(
            inputs.decoder_inputs[:, :prefix_length]
        ),
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            inputs.trajectory_padding_mask[
                :, :prefix_length
            ]
        ),
    )

    prefix_output = execute_model(
        model,
        prefix_inputs,
    )

    assert_representations_match(
        prefix_output,
        complete_output[:, :prefix_length],
    )


def test_batch_sample_isolation(
    model: HandwritingTransformer,
    inputs: AttentionTestInputs,
) -> None:
    """Prevent modifications to one sample from affecting another."""
    original_output = execute_model(
        model,
        inputs,
    )

    modified_text_tokens = (
        inputs.text_tokens.clone()
    )

    modified_decoder_inputs = (
        inputs.decoder_inputs.clone()
    )

    modified_text_tokens[0, 2] = 14

    modified_decoder_inputs[
        0, 1:, :2
    ] += 5.0

    modified_inputs = AttentionTestInputs(
        text_tokens=modified_text_tokens,
        decoder_inputs=modified_decoder_inputs,
        text_padding_mask=inputs.text_padding_mask,
        trajectory_padding_mask=(
            inputs.trajectory_padding_mask
        ),
    )

    modified_output = execute_model(
        model,
        modified_inputs,
    )

    assert_representations_match(
        modified_output[1],
        original_output[1],
    )

    assert_representations_differ(
        modified_output[0, :8],
        original_output[0, :8],
    )
