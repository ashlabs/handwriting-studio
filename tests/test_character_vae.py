
"""Test character-local VAE generation and handwriting composition."""

import numpy as np
import pytest
import torch

from handwriting_studio.character_trajectory_vae import (
    CharacterTrajectoryVAE,
)
from handwriting_studio.character_vae_loss import (
    calculate_character_vae_loss,
)
from handwriting_studio.character_vae_inference import (
    CharacterGenerationConfiguration,
    CharacterVAEGenerator,
    GeneratedCharacter,
)
from handwriting_studio.character_trajectory_preprocessing import (
    prepare_character_trajectory,
)
from handwriting_studio.handwriting_composition import (
    CompositionConfiguration,
    calculate_character_dimensions,
    calculate_maximum_character_width,
    position_character,
    compose_handwriting,
)


def create_character(
    character: str,
    width: float = 1.0,
    height: float = 2.0,
) -> GeneratedCharacter:
    """Create a deterministic synthetic character for layout tests."""
    return GeneratedCharacter(
        character=character,
        coordinates=np.array(
            [
                [0.0, 0.0],
                [width, height / 2],
                [0.0, height],
            ],
            dtype=np.float64,
        ),
        stroke_endings=np.array(
            [False, False, True],
            dtype=np.bool_,
        ),
    )


def test_character_preprocessing_shape() -> None:
    """Verify the fixed-length trajectory representation."""
    strokes = [
        np.array(
            [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]]
        )
    ]

    trajectory = prepare_character_trajectory(strokes)

    assert trajectory.shape == (48, 3)
    assert trajectory.dtype == np.float32
    assert np.isfinite(trajectory).all()
    assert np.abs(trajectory[:, :2]).max() <= 1.000001


def test_preprocessing_preserves_stroke_boundaries() -> None:
    """Verify disconnected strokes remain disconnected."""
    strokes = [
        np.array([[0.0, 0.0], [0.0, 2.0]]),
        np.array([[1.0, 0.0], [1.0, 2.0]]),
        np.array([[0.0, 1.0], [1.0, 1.0]]),
    ]

    trajectory = prepare_character_trajectory(strokes)

    assert trajectory[:, 2].sum() == 3
    assert trajectory[-1, 2] == 1


def test_single_point_stroke_preserved() -> None:
    """Verify isolated dots survive trajectory resampling."""
    strokes = [
        np.array([[0.0, 1.0], [0.0, 2.0]]),
        np.array([[0.0, 0.0]]),
    ]

    trajectory = prepare_character_trajectory(strokes)

    assert trajectory[:, 2].sum() == 2
    assert trajectory[-1, 2] == 1


def test_degenerate_character_rejected() -> None:
    """Reject characters without spatial extent."""
    with pytest.raises(ValueError):
        prepare_character_trajectory(
            [np.array([[1.0, 1.0], [1.0, 1.0]])]
        )


def test_vae_forward_dimensions() -> None:
    """Verify reconstruction and latent tensor dimensions."""
    model = CharacterTrajectoryVAE()

    trajectories = torch.rand(8, 48, 3)
    labels = torch.arange(8)

    output = model(trajectories, labels)

    assert output.prediction.coordinates.shape == (8, 48, 2)
    assert output.prediction.stroke_end_logits.shape == (8, 48)
    assert output.latent_mean.shape == (8, 32)
    assert output.latent_log_variance.shape == (8, 32)


def test_prior_generation_all_classes() -> None:
    """Verify generation supports all 62 character classes."""
    model = CharacterTrajectoryVAE().eval()

    with torch.no_grad():
        prediction = model.decode(
            torch.randn(62, 32),
            torch.arange(62),
        )

    assert prediction.coordinates.shape == (62, 48, 2)
    assert torch.isfinite(prediction.coordinates).all()
    assert torch.isfinite(prediction.stroke_end_logits).all()
    assert prediction.coordinates.abs().max() <= 1


def test_vae_loss_and_gradients() -> None:
    """Verify finite loss and gradients throughout the model."""
    model = CharacterTrajectoryVAE()

    trajectories = torch.rand(8, 48, 3)
    trajectories[:, :, :2] = (
        trajectories[:, :, :2] * 2 - 1
    )

    trajectories[:, :, 2] = 0
    trajectories[:, -1, 2] = 1

    labels = torch.arange(8)

    output = model(trajectories, labels)

    result = calculate_character_vae_loss(
        output,
        trajectories,
    )

    assert torch.isfinite(result.total_loss)

    result.total_loss.backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize(
    "text",
    ["Hello World", "ABC xyz 123", "2027", "a"],
)
def test_valid_text(text: str) -> None:
    """Accept supported alphanumeric text."""
    CharacterVAEGenerator.validate_text(text)


@pytest.mark.parametrize(
    "text",
    ["", "   ", "Hello!", "a\nb", "é", "a" * 121],
)
def test_invalid_text(text: str) -> None:
    """Reject unsupported or invalid text."""
    with pytest.raises(ValueError):
        CharacterVAEGenerator.validate_text(text)


@pytest.mark.parametrize(
    "settings",
    [
        {"random_seed": -1},
        {"variation_scale": -0.1},
        {"variation_scale": 2.1},
        {"variation_scale": float("nan")},
        {"stroke_end_threshold": 0.0},
        {"stroke_end_threshold": 1.0},
        {"sampling_method": "unsupported"},
    ],
)
def test_invalid_generation_configuration(
    settings: dict,
) -> None:
    """Reject invalid generation settings."""
    with pytest.raises(ValueError):
        CharacterGenerationConfiguration(**settings)


@pytest.mark.parametrize(
    "character,height,descender",
    [
        ("A", 100.0, 0.0),
        ("5", 100.0, 0.0),
        ("a", 65.0, 0.0),
        ("h", 100.0, 0.0),
        ("g", 95.0, 30.0),
        ("j", 130.0, 30.0),
        ("i", 90.0, 0.0),
        ("f", 110.0, 10.0),
    ],
)
def test_character_dimensions(
    character: str,
    height: float,
    descender: float,
) -> None:
    """Verify relative heights and descender depths."""
    actual = calculate_character_dimensions(
        character,
        CompositionConfiguration(),
    )

    assert actual == pytest.approx((height, descender))


def test_position_character_preserves_aspect_ratio() -> None:
    """Verify uniform scaling preserves generated proportions."""
    generated = create_character("A")

    positioned, _ = position_character(
        generated,
        0.0,
        CompositionConfiguration(),
    )

    original_extent = np.ptp(
        generated.coordinates,
        axis=0,
    )

    positioned_extent = np.ptp(
        positioned,
        axis=0,
    )

    assert (
        positioned_extent[0] / positioned_extent[1]
    ) == pytest.approx(
        original_extent[0] / original_extent[1]
    )


def test_excessive_character_width_limited() -> None:
    """Prevent flat trajectories from dominating the layout."""
    configuration = CompositionConfiguration()

    generated = create_character(
        "n",
        width=10.0,
        height=1.0,
    )

    positioned, _ = position_character(
        generated,
        0.0,
        configuration,
    )

    maximum_width = calculate_maximum_character_width(
        "n",
        configuration,
    )

    assert np.ptp(
        positioned[:, 0]
    ) <= maximum_width + 1e-6


def test_baseline_alignment() -> None:
    """Verify ordinary characters end at the writing baseline."""
    positioned, _ = position_character(
        create_character("a"),
        10.0,
        CompositionConfiguration(),
    )

    assert positioned[:, 0].min() == pytest.approx(10.0)
    assert positioned[:, 1].max() == pytest.approx(0.0)


def test_descender_alignment() -> None:
    """Verify descenders extend below the baseline."""
    positioned, _ = position_character(
        create_character("g"),
        0.0,
        CompositionConfiguration(),
    )

    assert positioned[:, 1].max() == pytest.approx(30.0)


def test_word_spacing() -> None:
    """Verify spaces increase separation between characters."""
    characters = [
        create_character("a"),
        create_character("b"),
    ]

    without_space = compose_handwriting(
        "ab",
        characters,
    )

    with_space = compose_handwriting(
        "a b",
        characters,
    )

    assert (
        with_space.width - without_space.width
    ) == pytest.approx(45.0)


def test_character_boundaries_preserved() -> None:
    """Prevent unintended connections between characters."""
    handwriting = compose_handwriting(
        "ab",
        [
            create_character("a"),
            create_character("b"),
        ],
    )

    assert handwriting.number_of_points == 6
    assert handwriting.number_of_strokes == 2
    assert handwriting.stroke_endings[2]
    assert handwriting.stroke_endings[5]
    assert handwriting.completed


def test_character_order_mismatch_rejected() -> None:
    """Reject trajectories inconsistent with requested text."""
    with pytest.raises(ValueError):
        compose_handwriting(
            "ab",
            [
                create_character("b"),
                create_character("a"),
            ],
        )
