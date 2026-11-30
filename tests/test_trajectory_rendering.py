
"""Regression tests for trajectory sampling, reconstruction, and rendering."""

import struct
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import torch

from handwriting_studio.generated_trajectory import (
    ReconstructedHandwriting,
    reconstruct_generated_handwriting,
    split_handwriting_strokes,
)
from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.generation_engine import GenerationResult
from handwriting_studio.handwriting_renderer import (
    calculate_canvas_strokes,
    export_handwriting,
    render_png,
    render_svg,
)
from handwriting_studio.mixture_density_head import (
    TrajectoryDistribution,
)
from handwriting_studio.rendering_configuration import (
    RenderingConfiguration,
)
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
)
from handwriting_studio.trajectory_sampling import (
    sample_correlated_displacement,
    sample_trajectory_point,
)


SVG_NAMESPACE = {
    "svg": "http://www.w3.org/2000/svg"
}


@pytest.fixture
def generation_result() -> GenerationResult:
    """Construct a two-stroke trajectory representing a letter A."""
    features = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [5.0, -10.0, 0.0, 0.0],
        [5.0, 10.0, 1.0, 0.0],
        [-7.5, -4.5, 0.0, 0.0],
        [5.0, 0.0, 1.0, 1.0],
    ])

    return GenerationResult(
        text="A",
        trajectory_features=features,
        configuration=GenerationConfiguration(),
        termination_reason="sequence_end",
        elapsed_seconds=1.0,
    )


@pytest.fixture
def normalization() -> NormalizationParameters:
    """Provide a known coordinate normalization scale."""
    return NormalizationParameters(
        shared_scale=10.0
    )


@pytest.fixture
def handwriting(
    generation_result: GenerationResult,
    normalization: NormalizationParameters,
) -> ReconstructedHandwriting:
    """Provide reconstructed fixture handwriting."""
    return reconstruct_generated_handwriting(
        generation_result,
        normalization,
    )


@pytest.fixture
def distribution() -> TrajectoryDistribution:
    """Construct a controlled Gaussian mixture distribution."""
    return TrajectoryDistribution(
        mixture_logits=torch.tensor([
            [[2.0, -1.0]]
        ]),
        coordinate_means=torch.tensor([
            [[
                [0.5, 0.1],
                [1.0, -0.4],
            ]]
        ]),
        coordinate_log_standard_deviations=torch.zeros(
            1, 1, 2, 2
        ),
        coordinate_correlations=torch.tensor([
            [[0.3, -0.4]]
        ]),
        stroke_end_logits=torch.tensor([[-5.0]]),
        sequence_end_logits=torch.tensor([[-5.0]]),
    )


def create_random_generator(
    seed: int = 42,
) -> torch.Generator:
    """Create an isolated CPU random generator."""
    return torch.Generator(
        device="cpu"
    ).manual_seed(seed)


@pytest.mark.parametrize(
    "overrides",
    [
        {"random_seed": -1},
        {"temperature": 0.0},
        {"temperature": 2.1},
        {"temperature": float("nan")},
        {"stroke_end_threshold": 0.0},
        {"sequence_end_threshold": 1.0},
        {"minimum_points": 1},
        {"maximum_points": 1},
        {"minimum_points": 10, "maximum_points": 5},
    ],
)
def test_invalid_generation_configuration(
    overrides: dict,
) -> None:
    """Reject invalid sampling and termination settings."""
    with pytest.raises(ValueError):
        replace(
            GenerationConfiguration(),
            **overrides,
        )


def test_gaussian_sampling_reference() -> None:
    """Verify correlated sampling against its analytical construction."""
    mean = torch.tensor([1.5, -0.75])
    standard_deviation = torch.tensor([0.8, 1.2])
    correlation = torch.tensor(0.65)

    reference_generator = create_random_generator()

    noise = torch.randn(
        2,
        generator=reference_generator,
    )

    expected = mean + standard_deviation * torch.stack([
        noise[0],
        (
            correlation * noise[0]
            + torch.sqrt(1 - correlation.square())
            * noise[1]
        ),
    ])

    actual = sample_correlated_displacement(
        coordinate_mean=mean,
        coordinate_standard_deviation=standard_deviation,
        coordinate_correlation=correlation,
        temperature=1.0,
        random_generator=create_random_generator(),
    )

    torch.testing.assert_close(actual, expected)


def test_temperature_variance_scaling() -> None:
    """Verify temperature scales Gaussian variance."""
    mean = torch.tensor([1.5, -0.75])

    arguments = {
        "coordinate_mean": mean,
        "coordinate_standard_deviation": torch.tensor(
            [0.8, 1.2]
        ),
        "coordinate_correlation": torch.tensor(0.65),
    }

    standard = sample_correlated_displacement(
        **arguments,
        temperature=1.0,
        random_generator=create_random_generator(),
    )

    reduced = sample_correlated_displacement(
        **arguments,
        temperature=0.25,
        random_generator=create_random_generator(),
    )

    torch.testing.assert_close(
        reduced - mean,
        0.5 * (standard - mean),
    )


@pytest.mark.parametrize(
    "correlation",
    [-1.0, 1.0, 1.1],
)
def test_invalid_gaussian_correlation(
    correlation: float,
) -> None:
    """Reject invalid correlation coefficients."""
    with pytest.raises(ValueError):
        sample_correlated_displacement(
            coordinate_mean=torch.zeros(2),
            coordinate_standard_deviation=torch.ones(2),
            coordinate_correlation=torch.tensor(
                correlation
            ),
            temperature=1.0,
            random_generator=create_random_generator(),
        )


def test_initial_displacement_zero(
    distribution: TrajectoryDistribution,
) -> None:
    """Preserve the deterministic initial displacement."""
    point = sample_trajectory_point(
        distribution=distribution,
        configuration=GenerationConfiguration(),
        random_generator=create_random_generator(),
        point_index=0,
    )

    assert point.shape == (4,)
    assert torch.equal(point[:2], torch.zeros(2))


def test_sampled_termination_consistency(
    distribution: TrajectoryDistribution,
) -> None:
    """Ensure sequence termination also ends the final stroke."""
    terminating_distribution = replace(
        distribution,
        sequence_end_logits=torch.tensor([[10.0]]),
    )

    point = sample_trajectory_point(
        distribution=terminating_distribution,
        configuration=GenerationConfiguration(),
        random_generator=create_random_generator(),
        point_index=1,
    )

    assert torch.equal(point[2:], torch.ones(2))


def test_minimum_generation_length(
    distribution: TrajectoryDistribution,
) -> None:
    """Prevent sequence termination before the minimum length."""
    terminating_distribution = replace(
        distribution,
        sequence_end_logits=torch.tensor([[10.0]]),
    )

    point = sample_trajectory_point(
        distribution=terminating_distribution,
        configuration=GenerationConfiguration(
            minimum_points=5,
        ),
        random_generator=create_random_generator(),
        point_index=2,
    )

    assert point[3].item() == 0.0


def test_coordinate_reconstruction(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Restore absolute geometry relative to the initial point."""
    expected = np.array([
        [0.0, 0.0],
        [50.0, -100.0],
        [100.0, 0.0],
        [25.0, -45.0],
        [75.0, -45.0],
    ])

    np.testing.assert_allclose(
        handwriting.coordinates,
        expected,
    )

    assert handwriting.width == 100.0
    assert handwriting.height == 100.0
    assert handwriting.number_of_points == 5


def test_stroke_separation(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Exclude pen-up transitions from visible stroke connections."""
    strokes = split_handwriting_strokes(
        handwriting
    )

    assert len(strokes) == 2
    assert [len(stroke) for stroke in strokes] == [3, 2]

    np.testing.assert_array_equal(
        np.concatenate(strokes),
        handwriting.coordinates,
    )


def test_reconstruction_does_not_modify_features(
    generation_result: GenerationResult,
    normalization: NormalizationParameters,
) -> None:
    """Preserve raw generated model outputs during reconstruction."""
    original_features = (
        generation_result.trajectory_features.clone()
    )

    reconstruct_generated_handwriting(
        generation_result,
        normalization,
    )

    assert torch.equal(
        original_features,
        generation_result.trajectory_features,
    )


def test_incomplete_trajectory_preserved(
    generation_result: GenerationResult,
    normalization: NormalizationParameters,
) -> None:
    """Retain unfinished strokes without inventing termination."""
    features = (
        generation_result.trajectory_features.clone()
    )

    features[-1, 2:] = 0

    incomplete_result = replace(
        generation_result,
        trajectory_features=features,
        termination_reason="maximum_points_reached",
    )

    reconstructed = reconstruct_generated_handwriting(
        incomplete_result,
        normalization,
    )

    assert not reconstructed.completed
    assert reconstructed.number_of_strokes == 2
    assert not reconstructed.stroke_endings[-1]

    assert len(
        split_handwriting_strokes(reconstructed)[-1]
    ) == 2


@pytest.mark.parametrize(
    "invalidity",
    [
        "nonfinite_coordinates",
        "nonbinary_flags",
        "nonzero_initial_displacement",
        "early_sequence_end",
        "missing_final_sequence_end",
        "missing_final_stroke_end",
    ],
)
def test_invalid_trajectory_rejected(
    generation_result: GenerationResult,
    normalization: NormalizationParameters,
    invalidity: str,
) -> None:
    """Reject malformed trajectory features."""
    features = (
        generation_result.trajectory_features.clone()
    )

    if invalidity == "nonfinite_coordinates":
        features[1, 0] = float("nan")

    elif invalidity == "nonbinary_flags":
        features[1, 2] = 0.5

    elif invalidity == "nonzero_initial_displacement":
        features[0, 0] = 1.0

    elif invalidity == "early_sequence_end":
        features[1, 3] = 1.0

    elif invalidity == "missing_final_sequence_end":
        features[-1, 3] = 0.0

    elif invalidity == "missing_final_stroke_end":
        features[-1, 2] = 0.0

    invalid_result = replace(
        generation_result,
        trajectory_features=features,
    )

    with pytest.raises(ValueError):
        reconstruct_generated_handwriting(
            invalid_result,
            normalization,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"canvas_width": 50},
        {"canvas_height": 5000},
        {"ink_color": "invalid"},
        {"background_color": "#123"},
        {"stroke_width": 0.0},
        {"margin": -1.0},
        {"margin": 600.0},
    ],
)
def test_invalid_rendering_configuration(
    overrides: dict,
) -> None:
    """Reject invalid canvas dimensions and visual settings."""
    with pytest.raises(ValueError):
        replace(
            RenderingConfiguration(),
            **overrides,
        )


def test_canvas_aspect_ratio(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Preserve geometry with shared horizontal and vertical scaling."""
    strokes = calculate_canvas_strokes(
        handwriting,
        RenderingConfiguration(),
    )

    coordinates = np.concatenate(strokes)

    extent = np.ptp(
        coordinates,
        axis=0,
    )

    assert extent[0] / extent[1] == pytest.approx(
        handwriting.width / handwriting.height
    )


def test_canvas_bounds(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Keep handwriting within the configured drawing area."""
    configuration = RenderingConfiguration()

    coordinates = np.concatenate(
        calculate_canvas_strokes(
            handwriting,
            configuration,
        )
    )

    tolerance = 1e-6

    assert (
        coordinates[:, 0].min()
        >= configuration.margin - tolerance
    )

    assert (
        coordinates[:, 0].max()
        <= configuration.canvas_width
        - configuration.margin
        + tolerance
    )

    assert (
        coordinates[:, 1].min()
        >= configuration.margin - tolerance
    )

    assert (
        coordinates[:, 1].max()
        <= configuration.canvas_height
        - configuration.margin
        - 24
        + tolerance
    )


def test_svg_stroke_paths(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Produce independent SVG paths for separate strokes."""
    root = ElementTree.fromstring(
        render_svg(handwriting)
    )

    paths = root.findall(
        ".//svg:path",
        SVG_NAMESPACE,
    )

    assert len(paths) == 2

    for path in paths:
        assert path.attrib["d"].startswith("M ")


def test_svg_custom_rendering_settings(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Apply configured colors and stroke width to SVG output."""
    configuration = RenderingConfiguration(
        ink_color="#FF0000",
        background_color="#EEEEEE",
        stroke_width=5.0,
    )

    root = ElementTree.fromstring(
        render_svg(
            handwriting,
            configuration,
        )
    )

    group = root.find(
        "svg:g",
        SVG_NAMESPACE,
    )

    background = root.find(
        "svg:rect",
        SVG_NAMESPACE,
    )

    assert group is not None
    assert background is not None

    assert group.attrib["stroke"] == "#FF0000"
    assert group.attrib["stroke-width"] == "5.0"
    assert background.attrib["fill"] == "#EEEEEE"


def test_svg_disclosure(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Include visible AI-generated disclosure."""
    root = ElementTree.fromstring(
        render_svg(handwriting)
    )

    label = root.find(
        "svg:text",
        SVG_NAMESPACE,
    )

    assert label is not None
    assert label.text == "AI-generated handwriting"


def test_svg_incomplete_disclosure(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Identify incomplete trajectories in exported output."""
    incomplete = replace(
        handwriting,
        completed=False,
    )

    svg = render_svg(incomplete)

    assert "Incomplete trajectory" in svg


def test_svg_escapes_requested_text(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Escape special characters in SVG metadata."""
    modified = replace(
        handwriting,
        text="A & B < C",
    )

    root = ElementTree.fromstring(
        render_svg(modified)
    )

    description = root.find(
        "svg:desc",
        SVG_NAMESPACE,
    )

    assert description is not None

    assert description.text == (
        "Requested text: A & B < C"
    )


def test_single_point_stroke(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Render isolated pen contacts as visible SVG circles."""
    isolated = replace(
        handwriting,
        coordinates=np.array([
            [0.0, 0.0],
            [50.0, 50.0],
        ]),
        stroke_endings=np.array([
            True,
            True,
        ]),
    )

    root = ElementTree.fromstring(
        render_svg(isolated)
    )

    circles = root.findall(
        ".//svg:circle",
        SVG_NAMESPACE,
    )

    assert len(circles) == 2


def test_png_dimensions(
    handwriting: ReconstructedHandwriting,
) -> None:
    """Produce valid PNG output at the configured dimensions."""
    configuration = RenderingConfiguration(
        canvas_width=600,
        canvas_height=300,
    )

    png = render_png(
        handwriting,
        configuration,
    )

    assert png[:8] == b"\x89PNG\r\n\x1a\n"

    dimensions = struct.unpack(
        ">II",
        png[16:24],
    )

    assert dimensions == (600, 300)


@pytest.mark.parametrize(
    "extension",
    [".svg", ".png"],
)
def test_handwriting_export(
    handwriting: ReconstructedHandwriting,
    tmp_path: Path,
    extension: str,
) -> None:
    """Export handwriting to supported file formats."""
    destination = (
        tmp_path
        / "exports"
        / f"handwriting{extension}"
    )

    export_handwriting(
        handwriting,
        destination,
    )

    assert destination.is_file()
    assert destination.stat().st_size > 0


def test_unsupported_export_format(
    handwriting: ReconstructedHandwriting,
    tmp_path: Path,
) -> None:
    """Reject unsupported export file formats."""
    with pytest.raises(
        ValueError,
        match="SVG or PNG",
    ):
        export_handwriting(
            handwriting,
            tmp_path / "handwriting.jpg",
        )
