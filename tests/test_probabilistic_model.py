
"""Regression tests for probabilistic handwriting model components.

Tests validate architecture configuration, positional encoding,
probability distribution constraints, mathematical loss correctness,
masking behavior, and gradient propagation independently of the
BRUSH dataset.
"""

import math
from dataclasses import replace

import pytest
import torch

from handwriting_studio.handwriting_model import HandwritingModel
from handwriting_studio.mixture_density_head import (
    MixtureDensityHead,
    TrajectoryDistribution,
)
from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)
from handwriting_studio.positional_encoding import (
    SinusoidalPositionalEncoding,
)
from handwriting_studio.trajectory_loss import (
    TrajectoryLoss,
    TrajectoryLossConfiguration,
    bivariate_gaussian_log_probability,
    gaussian_mixture_negative_log_likelihood,
)


@pytest.fixture
def configuration() -> HandwritingModelConfiguration:
    """Return a compact model configuration for regression tests."""
    return HandwritingModelConfiguration(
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


def test_baseline_configuration_dimensions() -> None:
    """Verify the derived baseline architecture dimensions."""
    configuration = HandwritingModelConfiguration()

    assert configuration.attention_head_dimension == 32
    assert configuration.output_dimension == 62


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_dimension": 127},
        {"attention_heads": 3},
        {"vocabulary_size": 3},
        {"padding_token_id": -1},
        {"decoder_input_features": 4},
        {"trajectory_target_features": 5},
        {"mixture_components": 0},
        {"dropout_probability": 1.0},
        {"maximum_text_length": 2},
        {"maximum_trajectory_length": 1},
        {"correlation_limit": 1.0},
        {"minimum_log_standard_deviation": 4.0},
    ],
)
def test_reject_invalid_model_configuration(
    overrides: dict,
) -> None:
    """Reject incompatible architecture settings."""
    with pytest.raises(ValueError):
        HandwritingModelConfiguration(**overrides)


def test_positional_encoding_reference() -> None:
    """Verify sine and cosine values at known positions."""
    encoding = SinusoidalPositionalEncoding(
        model_dimension=4,
        maximum_sequence_length=8,
        dropout_probability=0.0,
    )

    output = encoding(torch.zeros(2, 8, 4))

    expected = torch.tensor([
        math.sin(1.0),
        math.cos(1.0),
        math.sin(0.01),
        math.cos(0.01),
    ])

    torch.testing.assert_close(
        output[0, 1],
        expected,
    )

    torch.testing.assert_close(
        output[0],
        output[1],
    )


def test_positional_encoding_buffer() -> None:
    """Preserve a fixed, nonpersistent encoding buffer."""
    encoding = SinusoidalPositionalEncoding(
        model_dimension=32,
        maximum_sequence_length=16,
    )

    assert len(list(encoding.parameters())) == 0
    assert "encoding" in dict(encoding.named_buffers())
    assert "encoding" not in encoding.state_dict()


def test_positional_encoding_capacity() -> None:
    """Reject sequences exceeding the configured capacity."""
    encoding = SinusoidalPositionalEncoding(
        model_dimension=32,
        maximum_sequence_length=8,
    )

    with pytest.raises(ValueError):
        encoding(torch.zeros(2, 9, 32))


def test_mixture_distribution_shapes(
    configuration: HandwritingModelConfiguration,
) -> None:
    """Verify all probabilistic output dimensions."""
    head = MixtureDensityHead(configuration)

    distribution = head(torch.zeros(2, 5, 32))

    assert distribution.mixture_logits.shape == (2, 5, 3)
    assert distribution.coordinate_means.shape == (2, 5, 3, 2)

    assert (
        distribution.coordinate_log_standard_deviations.shape
        == (2, 5, 3, 2)
    )

    assert distribution.coordinate_correlations.shape == (2, 5, 3)
    assert distribution.stroke_end_logits.shape == (2, 5)
    assert distribution.sequence_end_logits.shape == (2, 5)


def test_mixture_probability_normalization(
    configuration: HandwritingModelConfiguration,
) -> None:
    """Verify normalized mixture and termination probabilities."""
    head = MixtureDensityHead(configuration)

    distribution = head(torch.randn(2, 5, 32))

    torch.testing.assert_close(
        distribution.mixture_probabilities.sum(dim=-1),
        torch.ones(2, 5),
    )

    assert torch.all(
        distribution.mixture_probabilities >= 0
    )

    for probabilities in (
        distribution.stroke_end_probabilities,
        distribution.sequence_end_probabilities,
    ):
        assert torch.all(probabilities >= 0)
        assert torch.all(probabilities <= 1)


def test_extreme_distribution_constraints(
    configuration: HandwritingModelConfiguration,
) -> None:
    """Maintain valid Gaussian parameters for extreme raw outputs."""
    head = MixtureDensityHead(configuration)

    raw_parameters = torch.zeros(
        1, 1, configuration.output_dimension
    )

    components = configuration.mixture_components

    raw_parameters[..., 3 * components:4 * components] = -1000
    raw_parameters[..., 4 * components:5 * components] = 1000
    raw_parameters[..., 5 * components:6 * components] = -1000

    distribution = head.transform_parameters(raw_parameters)

    log_deviations = (
        distribution.coordinate_log_standard_deviations
    )

    assert torch.all(
        log_deviations[..., 0]
        == configuration.minimum_log_standard_deviation
    )

    assert torch.all(
        log_deviations[..., 1]
        == configuration.maximum_log_standard_deviation
    )

    assert torch.all(
        distribution.coordinate_correlations.abs()
        <= configuration.correlation_limit
    )

    deviations = distribution.coordinate_standard_deviations

    covariance_determinants = (
        deviations[..., 0].square()
        * deviations[..., 1].square()
        * (1 - distribution.coordinate_correlations.square())
    )

    assert torch.isfinite(covariance_determinants).all()
    assert torch.all(covariance_determinants > 0)


@pytest.mark.parametrize(
    "coordinates, expected_loss",
    [
        ([0.0, 0.0], math.log(2 * math.pi)),
        ([1.0, 0.0], math.log(2 * math.pi) + 0.5),
        ([1.0, 1.0], math.log(2 * math.pi) + 1.0),
        ([2.0, 2.0], math.log(2 * math.pi) + 4.0),
    ],
)
def test_standard_gaussian_reference(
    coordinates: list[float],
    expected_loss: float,
) -> None:
    """Match analytical standard bivariate Gaussian losses."""
    loss = gaussian_mixture_negative_log_likelihood(
        target_coordinates=torch.tensor([coordinates]),
        mixture_logits=torch.zeros(1, 1),
        coordinate_means=torch.zeros(1, 1, 2),
        coordinate_log_standard_deviations=torch.zeros(1, 1, 2),
        coordinate_correlations=torch.zeros(1, 1),
    )

    torch.testing.assert_close(
        loss,
        torch.tensor([expected_loss]),
    )


def test_correlated_gaussian_reference() -> None:
    """Match PyTorch's correlated multivariate normal distribution."""
    target = torch.tensor([[1.2, -0.4]])
    means = torch.tensor([[[0.3, 0.2]]])
    deviations = torch.tensor([[[1.5, 0.7]]])
    correlations = torch.tensor([[0.6]])

    covariance = 0.6 * 1.5 * 0.7

    reference = torch.distributions.MultivariateNormal(
        loc=means[0, 0],
        covariance_matrix=torch.tensor([
            [1.5 ** 2, covariance],
            [covariance, 0.7 ** 2],
        ]),
    )

    actual = bivariate_gaussian_log_probability(
        target_coordinates=target,
        coordinate_means=means,
        coordinate_log_standard_deviations=deviations.log(),
        coordinate_correlations=correlations,
    ).squeeze(-1)

    torch.testing.assert_close(
        actual,
        reference.log_prob(target),
    )


def test_identical_mixture_components() -> None:
    """Verify that identical components preserve Gaussian density."""
    target = torch.tensor([[0.8, -0.4]])

    single_component_loss = (
        gaussian_mixture_negative_log_likelihood(
            target_coordinates=target,
            mixture_logits=torch.zeros(1, 1),
            coordinate_means=torch.zeros(1, 1, 2),
            coordinate_log_standard_deviations=torch.zeros(1, 1, 2),
            coordinate_correlations=torch.zeros(1, 1),
        )
    )

    multiple_component_loss = (
        gaussian_mixture_negative_log_likelihood(
            target_coordinates=target,
            mixture_logits=torch.tensor([[2.0, -1.0, 0.5]]),
            coordinate_means=torch.zeros(1, 3, 2),
            coordinate_log_standard_deviations=torch.zeros(1, 3, 2),
            coordinate_correlations=torch.zeros(1, 3),
        )
    )

    torch.testing.assert_close(
        multiple_component_loss,
        single_component_loss,
    )


@pytest.fixture
def loss_inputs() -> tuple[
    TrajectoryDistribution,
    torch.Tensor,
    torch.Tensor,
]:
    """Construct valid trajectory predictions and padded targets."""
    distribution = TrajectoryDistribution(
        mixture_logits=torch.zeros(1, 4, 2),
        coordinate_means=torch.zeros(1, 4, 2, 2),
        coordinate_log_standard_deviations=torch.zeros(1, 4, 2, 2),
        coordinate_correlations=torch.zeros(1, 4, 2),
        stroke_end_logits=torch.zeros(1, 4),
        sequence_end_logits=torch.zeros(1, 4),
    )

    targets = torch.tensor([
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    ])

    padding_mask = torch.tensor([
        [False, False, False, True]
    ])

    return distribution, targets, padding_mask


def test_loss_reference_values(loss_inputs: tuple) -> None:
    """Verify loss normalization and applicable point counts."""
    distribution, targets, padding_mask = loss_inputs

    result = TrajectoryLoss()(
        distribution,
        targets,
        padding_mask,
    )

    assert result.coordinate_point_count.item() == 2
    assert result.termination_point_count.item() == 3

    expected_coordinate_loss = math.log(2 * math.pi) + 0.75

    torch.testing.assert_close(
        result.coordinate_loss,
        torch.tensor(expected_coordinate_loss),
    )

    for loss in (
        result.stroke_end_loss,
        result.sequence_end_loss,
    ):
        torch.testing.assert_close(
            loss,
            torch.tensor(math.log(2)),
        )

    torch.testing.assert_close(
        result.total_loss,
        result.coordinate_loss
        + result.stroke_end_loss
        + result.sequence_end_loss,
    )


def test_initial_and_padded_coordinates_excluded(
    loss_inputs: tuple,
) -> None:
    """Exclude deterministic and padded coordinate targets."""
    distribution, targets, padding_mask = loss_inputs

    original = TrajectoryLoss()(
        distribution, targets, padding_mask
    )

    modified_targets = targets.clone()
    modified_targets[:, 0, :2] = 1000
    modified_targets[padding_mask] = 1000

    modified = TrajectoryLoss()(
        distribution,
        modified_targets,
        padding_mask,
    )

    torch.testing.assert_close(
        original.total_loss,
        modified.total_loss,
    )


def test_nonfinite_padded_predictions_excluded(
    loss_inputs: tuple,
) -> None:
    """Exclude nonfinite padded predictions before evaluating loss."""
    distribution, targets, padding_mask = loss_inputs

    original = TrajectoryLoss()(
        distribution, targets, padding_mask
    )

    modified_means = distribution.coordinate_means.clone()
    modified_means[padding_mask] = float("nan")

    modified_distribution = replace(
        distribution,
        coordinate_means=modified_means,
    )

    modified = TrajectoryLoss()(
        modified_distribution,
        targets,
        padding_mask,
    )

    torch.testing.assert_close(
        original.total_loss,
        modified.total_loss,
    )


def test_positive_class_weighting(loss_inputs: tuple) -> None:
    """Verify positive-class weighting against analytical BCE."""
    distribution, targets, padding_mask = loss_inputs

    configuration = TrajectoryLossConfiguration(
        stroke_end_positive_weight=10.0,
        sequence_end_positive_weight=100.0,
    )

    result = TrajectoryLoss(configuration)(
        distribution,
        targets,
        padding_mask,
    )

    torch.testing.assert_close(
        result.stroke_end_loss,
        torch.tensor(12 * math.log(2) / 3),
    )

    torch.testing.assert_close(
        result.sequence_end_loss,
        torch.tensor(102 * math.log(2) / 3),
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"coordinate_loss_weight": -1.0},
        {"stroke_end_positive_weight": 0.0},
        {"sequence_end_positive_weight": float("inf")},
        {
            "coordinate_loss_weight": 0.0,
            "stroke_end_loss_weight": 0.0,
            "sequence_end_loss_weight": 0.0,
        },
    ],
)
def test_invalid_loss_configuration(overrides: dict) -> None:
    """Reject invalid loss weighting configurations."""
    with pytest.raises(ValueError):
        TrajectoryLossConfiguration(**overrides)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(),
                reason="MPS device is unavailable",
            ),
        ),
    ],
)
def test_complete_model_optimization(
    configuration: HandwritingModelConfiguration,
    device: str,
) -> None:
    """Verify finite gradients and parameter updates end to end."""
    torch.manual_seed(42)

    model = HandwritingModel(configuration).to(device)

    loss_function = TrajectoryLoss(
        TrajectoryLossConfiguration(
            stroke_end_positive_weight=10.0,
            sequence_end_positive_weight=100.0,
        )
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
    )

    text_tokens = torch.tensor(
        [[1, 3, 4, 2]],
        dtype=torch.int64,
        device=device,
    )

    targets = torch.tensor(
        [[
            [0.0, 0.0, 0.0, 0.0],
            [0.5, 0.2, 0.0, 0.0],
            [0.1, 0.3, 1.0, 1.0],
        ]],
        dtype=torch.float32,
        device=device,
    )

    decoder_inputs = torch.zeros(
        1, 3, 5, device=device
    )

    decoder_inputs[:, 0, 4] = 1.0
    decoder_inputs[:, 1:, :4] = targets[:, :-1]

    text_padding_mask = torch.zeros(
        1, 4, dtype=torch.bool, device=device
    )

    trajectory_padding_mask = torch.zeros(
        1, 3, dtype=torch.bool, device=device
    )

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    optimizer.zero_grad(set_to_none=True)

    distribution = model(
        text_tokens=text_tokens,
        decoder_inputs=decoder_inputs,
        text_padding_mask=text_padding_mask,
        trajectory_padding_mask=trajectory_padding_mask,
    )

    result = loss_function(
        distribution,
        targets,
        trajectory_padding_mask,
    )

    assert torch.isfinite(result.total_loss)

    result.total_loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True,
    )

    optimizer.step()

    assert all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    )

    for component_prefix in (
        "transformer.text_embedding.",
        "transformer.trajectory_projection.",
        "transformer.encoder.",
        "transformer.decoder.",
        "mixture_density_head.",
    ):
        assert any(
            not torch.equal(
                parameter.detach(),
                initial_parameters[name],
            )
            for name, parameter in model.named_parameters()
            if name.startswith(component_prefix)
        )

    assert torch.all(
        model.transformer.text_embedding.weight[
            configuration.padding_token_id
        ] == 0
    )
