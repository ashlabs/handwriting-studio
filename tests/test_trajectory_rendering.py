"""Regression tests for handwriting rendering and export."""

import struct
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from handwriting_studio.generated_trajectory import (
    ReconstructedHandwriting,
    split_handwriting_strokes,
)
from handwriting_studio.handwriting_renderer import (
    calculate_canvas_strokes,
    export_handwriting,
    render_png,
    render_svg,
)
from handwriting_studio.rendering_configuration import (
    RenderingConfiguration,
)


SVG_NAMESPACE = {
    "svg": "http://www.w3.org/2000/svg"
}


@pytest.fixture
def handwriting() -> ReconstructedHandwriting:
    """Provide a two-stroke trajectory representing the letter A."""
    return ReconstructedHandwriting(
        text="A",
        coordinates=np.array([
            [0.0, 0.0],
            [50.0, -100.0],
            [100.0, 0.0],
            [25.0, -45.0],
            [75.0, -45.0],
        ]),
        stroke_endings=np.array([
            False, False, True, False, True
        ]),
        completed=True,
    )


def test_trajectory_dimensions(
    handwriting: ReconstructedHandwriting,
) -> None:
    assert handwriting.width == 100.0
    assert handwriting.height == 100.0
    assert handwriting.number_of_points == 5
    assert handwriting.number_of_strokes == 2


def test_stroke_separation(
    handwriting: ReconstructedHandwriting,
) -> None:
    strokes = split_handwriting_strokes(handwriting)

    assert len(strokes) == 2
    assert [len(stroke) for stroke in strokes] == [3, 2]

    np.testing.assert_array_equal(
        np.concatenate(strokes),
        handwriting.coordinates,
    )


def test_incomplete_stroke_preserved(
    handwriting: ReconstructedHandwriting,
) -> None:
    incomplete = replace(
        handwriting,
        stroke_endings=np.array([
            False, False, True, False, False
        ]),
        completed=False,
    )

    assert incomplete.number_of_strokes == 2
    assert not incomplete.stroke_endings[-1]

    strokes = split_handwriting_strokes(incomplete)

    assert len(strokes) == 2
    assert len(strokes[-1]) == 2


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
    with pytest.raises(ValueError):
        replace(RenderingConfiguration(), **overrides)


def test_canvas_aspect_ratio(
    handwriting: ReconstructedHandwriting,
) -> None:
    strokes = calculate_canvas_strokes(
        handwriting,
        RenderingConfiguration(),
    )

    extent = np.ptp(np.concatenate(strokes), axis=0)

    assert extent[0] / extent[1] == pytest.approx(
        handwriting.width / handwriting.height
    )


def test_canvas_bounds(
    handwriting: ReconstructedHandwriting,
) -> None:
    configuration = RenderingConfiguration()

    coordinates = np.concatenate(
        calculate_canvas_strokes(
            handwriting,
            configuration,
        )
    )

    tolerance = 1e-6

    assert coordinates[:, 0].min() >= (
        configuration.margin - tolerance
    )

    assert coordinates[:, 0].max() <= (
        configuration.canvas_width
        - configuration.margin
        + tolerance
    )

    assert coordinates[:, 1].min() >= (
        configuration.margin - tolerance
    )

    assert coordinates[:, 1].max() <= (
        configuration.canvas_height
        - configuration.margin
        - 24
        + tolerance
    )


def test_svg_stroke_paths(
    handwriting: ReconstructedHandwriting,
) -> None:
    root = ElementTree.fromstring(render_svg(handwriting))

    paths = root.findall(".//svg:path", SVG_NAMESPACE)

    assert len(paths) == 2
    assert all(
        path.attrib["d"].startswith("M ")
        for path in paths
    )


def test_svg_custom_rendering_settings(
    handwriting: ReconstructedHandwriting,
) -> None:
    configuration = RenderingConfiguration(
        ink_color="#FF0000",
        background_color="#EEEEEE",
        stroke_width=5.0,
    )

    root = ElementTree.fromstring(
        render_svg(handwriting, configuration)
    )

    group = root.find("svg:g", SVG_NAMESPACE)
    background = root.find("svg:rect", SVG_NAMESPACE)

    assert group is not None
    assert background is not None
    assert group.attrib["stroke"] == "#FF0000"
    assert group.attrib["stroke-width"] == "5.0"
    assert background.attrib["fill"] == "#EEEEEE"


def test_svg_disclosure(
    handwriting: ReconstructedHandwriting,
) -> None:
    root = ElementTree.fromstring(render_svg(handwriting))

    label = root.find("svg:text", SVG_NAMESPACE)

    assert label is not None
    assert label.text == "AI-generated handwriting"


def test_svg_incomplete_disclosure(
    handwriting: ReconstructedHandwriting,
) -> None:
    incomplete = replace(handwriting, completed=False)

    assert "Incomplete trajectory" in render_svg(incomplete)


def test_svg_escapes_requested_text(
    handwriting: ReconstructedHandwriting,
) -> None:
    modified = replace(handwriting, text="A & B < C")

    root = ElementTree.fromstring(render_svg(modified))
    description = root.find("svg:desc", SVG_NAMESPACE)

    assert description is not None
    assert description.text == "Requested text: A & B < C"


def test_single_point_stroke(
    handwriting: ReconstructedHandwriting,
) -> None:
    isolated = replace(
        handwriting,
        coordinates=np.array([
            [0.0, 0.0],
            [50.0, 50.0],
        ]),
        stroke_endings=np.array([True, True]),
    )

    root = ElementTree.fromstring(render_svg(isolated))

    circles = root.findall(".//svg:circle", SVG_NAMESPACE)

    assert len(circles) == 2


def test_png_dimensions(
    handwriting: ReconstructedHandwriting,
) -> None:
    configuration = RenderingConfiguration(
        canvas_width=600,
        canvas_height=300,
    )

    png = render_png(handwriting, configuration)

    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png[16:24]) == (600, 300)


@pytest.mark.parametrize("extension", [".svg", ".png"])
def test_handwriting_export(
    handwriting: ReconstructedHandwriting,
    tmp_path: Path,
    extension: str,
) -> None:
    destination = (
        tmp_path / "exports" / f"handwriting{extension}"
    )

    export_handwriting(handwriting, destination)

    assert destination.is_file()
    assert destination.stat().st_size > 0


def test_unsupported_export_format(
    handwriting: ReconstructedHandwriting,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="SVG or PNG"):
        export_handwriting(
            handwriting,
            tmp_path / "handwriting.jpg",
        )