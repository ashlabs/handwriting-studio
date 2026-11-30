"""Validate reconstruction and handwriting export."""

import struct
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from handwriting_studio.generated_trajectory import (
    reconstruct_generated_handwriting,
    split_handwriting_strokes,
)
from handwriting_studio.generation_configuration import (
    GenerationConfiguration,
)
from handwriting_studio.generation_engine import (
    GenerationResult,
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
from handwriting_studio.trajectory_preprocessing import (
    NormalizationParameters,
)


# Two manually defined strokes representing the letter A.
# This fixture is not model-generated handwriting.
absolute_coordinates = np.array([
    [0.0, 100.0],
    [50.0, 0.0],
    [100.0, 100.0],
    [25.0, 55.0],
    [75.0, 55.0],
])

# Generated trajectories are reconstructed relative to their origin.
expected_coordinates = (
    absolute_coordinates - absolute_coordinates[0]
)

scale = 10.0

displacements = np.zeros((5, 2))

displacements[1:] = (
    np.diff(absolute_coordinates, axis=0)
    / scale
)

features = np.column_stack([
    displacements,
    [0, 0, 1, 0, 1],
    [0, 0, 0, 0, 1],
])

result = GenerationResult(
    text="A",
    trajectory_features=torch.tensor(
        features,
        dtype=torch.float32,
    ),
    configuration=GenerationConfiguration(),
    termination_reason="sequence_end",
    elapsed_seconds=1.0,
)

normalization = NormalizationParameters(
    shared_scale=scale
)

handwriting = reconstruct_generated_handwriting(
    result,
    normalization,
)

configuration = RenderingConfiguration()

strokes = split_handwriting_strokes(
    handwriting
)

canvas_strokes = calculate_canvas_strokes(
    handwriting,
    configuration,
)

svg = render_svg(
    handwriting,
    configuration,
)

png = render_png(
    handwriting,
    configuration,
)

root = ElementTree.fromstring(svg)

namespace = {
    "svg": "http://www.w3.org/2000/svg"
}

svg_paths = root.findall(
    ".//svg:path",
    namespace,
)

png_width, png_height = struct.unpack(
    ">II",
    png[16:24],
)

incomplete_features = (
    result.trajectory_features.clone()
)

incomplete_features[-1, 2:] = 0

incomplete_result = GenerationResult(
    text="A",
    trajectory_features=incomplete_features,
    configuration=GenerationConfiguration(),
    termination_reason="maximum_points_reached",
    elapsed_seconds=1.0,
)

incomplete_handwriting = (
    reconstruct_generated_handwriting(
        incomplete_result,
        normalization,
    )
)

incomplete_svg = render_svg(
    incomplete_handwriting,
    configuration,
)

canvas_coordinates = np.concatenate(
    canvas_strokes,
    axis=0,
)

canvas_extent = np.ptp(
    canvas_coordinates,
    axis=0,
)

checks = {
    "coordinate_reconstruction": np.allclose(
        handwriting.coordinates,
        expected_coordinates,
    ),
    "generated_point_count": (
        handwriting.number_of_points == 5
    ),
    "stroke_count": (
        handwriting.number_of_strokes == 2
    ),
    "stroke_separation": (
        [len(stroke) for stroke in strokes]
        == [3, 2]
    ),
    "stroke_coordinates_preserved": (
        np.allclose(
            np.concatenate(strokes),
            expected_coordinates,
        )
    ),
    "aspect_ratio_preserved": np.isclose(
        canvas_extent[0] / canvas_extent[1],
        handwriting.width / handwriting.height,
    ),
    "horizontal_canvas_bounds": (
        canvas_coordinates[:, 0].min()
        >= configuration.margin - 1e-6
        and canvas_coordinates[:, 0].max()
        <= (
            configuration.canvas_width
            - configuration.margin
            + 1e-6
        )
    ),
    "vertical_canvas_bounds": (
        canvas_coordinates[:, 1].min()
        >= configuration.margin - 1e-6
        and canvas_coordinates[:, 1].max()
        <= (
            configuration.canvas_height
            - configuration.margin
            - 24
            + 1e-6
        )
    ),
    "svg_stroke_paths": (
        len(svg_paths) == 2
    ),
    "png_signature": (
        png[:8] == b"\x89PNG\r\n\x1a\n"
    ),
    "png_dimensions": (
        png_width == configuration.canvas_width
        and png_height == configuration.canvas_height
    ),
    "generation_disclosure": (
        "AI-generated handwriting" in svg
    ),
    "incomplete_status_preserved": (
        not incomplete_handwriting.completed
    ),
    "incomplete_final_stroke_preserved": (
        len(
            split_handwriting_strokes(
                incomplete_handwriting
            )[-1]
        ) == 2
    ),
    "incomplete_disclosure": (
        "Incomplete trajectory" in incomplete_svg
    ),
}

print("=== RECONSTRUCTION ===")
print("Points:", handwriting.number_of_points)
print("Strokes:", handwriting.number_of_strokes)
print("Stroke lengths:", [len(s) for s in strokes])
print("Width:", handwriting.width)
print("Height:", handwriting.height)

print("\n=== RENDERING ===")
print("SVG paths:", len(svg_paths))
print("PNG dimensions:", (png_width, png_height))
print("PNG bytes:", len(png))

print("\n=== ACCEPTANCE CHECKS ===")

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

assert all(checks.values())

output_directory = Path(
    "outputs/rendering_validation"
)

export_handwriting(
    handwriting,
    output_directory / "synthetic_fixture.svg",
    configuration,
)

export_handwriting(
    handwriting,
    output_directory / "synthetic_fixture.png",
    configuration,
)

print("\n=== RESULT ===")

print(
    "Acceptance checks:",
    f"{sum(checks.values())}/{len(checks)}",
)

print("All rendering checks: PASS")
print("Synthetic fixture exports:", output_directory)