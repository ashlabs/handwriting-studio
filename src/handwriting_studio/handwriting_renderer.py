"""SVG and PNG rendering for model-generated handwriting.

Rendering preserves reconstructed stroke geometry and aspect ratio.
No smoothing, character substitution, or trajectory correction is
performed.
"""

import io
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from handwriting_studio.generated_trajectory import (
    ReconstructedHandwriting,
    split_handwriting_strokes,
)
from handwriting_studio.rendering_configuration import (
    RenderingConfiguration,
)


LABEL_HEIGHT = 24.0


def calculate_canvas_strokes(
    handwriting: ReconstructedHandwriting,
    configuration: RenderingConfiguration,
) -> tuple[NDArray[np.float64], ...]:
    """Map reconstructed strokes into the available canvas area.

    A shared geometric scale preserves the original aspect ratio.
    Coordinates are centered without altering stroke geometry.
    """
    coordinates = handwriting.coordinates

    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)

    extent = maximum - minimum

    available_width = (
        configuration.canvas_width
        - 2 * configuration.margin
    )

    available_height = (
        configuration.canvas_height
        - 2 * configuration.margin
        - LABEL_HEIGHT
    )

    scale_candidates = []

    if extent[0] > 0:
        scale_candidates.append(
            available_width / extent[0]
        )

    if extent[1] > 0:
        scale_candidates.append(
            available_height / extent[1]
        )

    scale = (
        min(scale_candidates)
        if scale_candidates
        else 1.0
    )

    scaled_extent = extent * scale

    offset = np.array([
        configuration.margin
        + (available_width - scaled_extent[0]) / 2,
        configuration.margin
        + (available_height - scaled_extent[1]) / 2,
    ])

    return tuple(
        (stroke - minimum) * scale + offset
        for stroke in split_handwriting_strokes(handwriting)
    )


def generation_label(
    handwriting: ReconstructedHandwriting,
) -> str:
    """Return the visible generation disclosure."""
    if handwriting.completed:
        return "AI-generated handwriting"

    return "AI-generated handwriting | Incomplete trajectory"


def render_svg(
    handwriting: ReconstructedHandwriting,
    configuration: RenderingConfiguration = (
        RenderingConfiguration()
    ),
) -> str:
    """Render generated handwriting as a standalone SVG document."""
    width = configuration.canvas_width
    height = configuration.canvas_height

    root = ElementTree.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
            "role": "img",
        },
    )

    ElementTree.SubElement(
        root,
        "title",
    ).text = generation_label(handwriting)

    ElementTree.SubElement(
        root,
        "desc",
    ).text = (
        f"Requested text: {handwriting.text}"
    )

    ElementTree.SubElement(
        root,
        "rect",
        {
            "width": str(width),
            "height": str(height),
            "fill": configuration.background_color,
        },
    )

    group = ElementTree.SubElement(
        root,
        "g",
        {
            "fill": "none",
            "stroke": configuration.ink_color,
            "stroke-width": str(configuration.stroke_width),
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
        },
    )

    for stroke in calculate_canvas_strokes(
        handwriting,
        configuration,
    ):
        if (
            len(stroke) == 1
            or np.all(stroke == stroke[0])
        ):
            ElementTree.SubElement(
                group,
                "circle",
                {
                    "cx": f"{stroke[0, 0]:.6f}",
                    "cy": f"{stroke[0, 1]:.6f}",
                    "r": str(configuration.stroke_width / 2),
                    "fill": configuration.ink_color,
                    "stroke": "none",
                },
            )

            continue

        path_commands = [
            f"M {stroke[0, 0]:.6f} {stroke[0, 1]:.6f}"
        ]

        path_commands.extend(
            f"L {point[0]:.6f} {point[1]:.6f}"
            for point in stroke[1:]
        )

        ElementTree.SubElement(
            group,
            "path",
            {
                "d": " ".join(path_commands),
            },
        )

    label = ElementTree.SubElement(
        root,
        "text",
        {
            "x": str(configuration.margin),
            "y": str(height - 8),
            "fill": configuration.ink_color,
            "font-family": "sans-serif",
            "font-size": "12",
        },
    )

    label.text = generation_label(handwriting)

    return ElementTree.tostring(
        root,
        encoding="unicode",
    )


def render_png(
    handwriting: ReconstructedHandwriting,
    configuration: RenderingConfiguration = (
        RenderingConfiguration()
    ),
) -> bytes:
    """Render generated handwriting as PNG image bytes."""
    width = configuration.canvas_width
    height = configuration.canvas_height

    dpi = 100

    figure = Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor=configuration.background_color,
    )

    canvas = FigureCanvasAgg(figure)

    axes = figure.add_axes([0, 0, 1, 1])

    axes.set_xlim(0, width)
    axes.set_ylim(height, 0)

    axes.set_aspect("equal")
    axes.set_axis_off()

    stroke_width_points = (
        configuration.stroke_width * 72 / dpi
    )

    for stroke in calculate_canvas_strokes(
        handwriting,
        configuration,
    ):
        if (
            len(stroke) == 1
            or np.all(stroke == stroke[0])
        ):
            axes.plot(
                stroke[0, 0],
                stroke[0, 1],
                marker="o",
                markersize=stroke_width_points,
                markeredgewidth=0,
                color=configuration.ink_color,
            )

            continue

        axes.plot(
            stroke[:, 0],
            stroke[:, 1],
            color=configuration.ink_color,
            linewidth=stroke_width_points,
            solid_capstyle="round",
            solid_joinstyle="round",
        )

    axes.text(
        configuration.margin,
        height - 8,
        generation_label(handwriting),
        fontsize=12 * 72 / dpi,
        color=configuration.ink_color,
        verticalalignment="baseline",
    )

    buffer = io.BytesIO()

    canvas.print_png(buffer)

    image_bytes = buffer.getvalue()

    figure.clear()

    return image_bytes


def export_handwriting(
    handwriting: ReconstructedHandwriting,
    destination: Path,
    configuration: RenderingConfiguration = (
        RenderingConfiguration()
    ),
) -> None:
    """Export generated handwriting in the requested file format."""
    suffix = destination.suffix.lower()

    if suffix not in (".svg", ".png"):
        raise ValueError(
            "Handwriting export must use SVG or PNG format"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if suffix == ".svg":
        destination.write_text(
            render_svg(handwriting, configuration),
            encoding="utf-8",
        )

    else:
        destination.write_bytes(
            render_png(handwriting, configuration)
        )