
"""Local interactive application for AI Handwriting Studio."""

import argparse
import logging
import os
import secrets
from pathlib import Path

# Disable Gradio usage analytics before importing Gradio.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr

from handwriting_studio.application_service import (
    HandwritingApplicationService,
    HandwritingRequest,
)


PROJECT_ROOT = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints/character_vae/best.pt"
)

STATISTICS_PATH = (
    PROJECT_ROOT
    / "outputs/character_vae_sampling/latent_statistics.pt"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "outputs/application"
)

LOGGER = logging.getLogger(__name__)


def randomize_seed() -> int:
    """Return a randomly selected seed for handwriting generation."""
    return secrets.randbelow(2**31)


def build_application(
    service: HandwritingApplicationService,
) -> gr.Blocks:
    """Build the interactive handwriting generation interface."""

    def generate_handwriting(
        text: str,
        variation: float,
        seed: int | float,
        ink_color: str,
        stroke_width: float,
    ) -> tuple[
        str | None,
        str | None,
        str | None,
        str,
    ]:
        """Generate handwriting from explicit user input."""
        try:
            if seed is None or int(seed) != seed:
                raise ValueError(
                    "Random seed must be an integer."
                )

            if not 0 <= int(seed) <= 2**31 - 1:
                raise ValueError(
                    "Random seed must be between "
                    "0 and 2147483647."
                )

            request = HandwritingRequest(
                text=text,
                random_seed=int(seed),
                variation_scale=float(variation),
                ink_color=ink_color,
                stroke_width=float(stroke_width),
            )

            response = service.generate(request)

        except (ValueError, TypeError, OverflowError) as error:
            return (
                None,
                None,
                None,
                f"**Input error:** {error}",
            )

        except Exception:
            LOGGER.exception(
                "Handwriting generation failed."
            )

            return (
                None,
                None,
                None,
                "**Generation failed.** "
                "See the terminal for diagnostic details.",
            )

        status = (
            "**Generation complete**\n\n"
            f"- Characters: {response.character_count}\n"
            f"- Trajectory points: "
            f"{response.trajectory_point_count}\n"
            f"- Pen strokes: {response.stroke_count}\n"
            f"- Random seed: {response.random_seed}\n"
            f"- Generation time: "
            f"{response.generation_seconds:.3f} seconds"
        )

        return (
            str(response.png_path),
            str(response.png_path),
            str(response.svg_path),
            status,
        )

    with gr.Blocks(
        title="AI Handwriting Studio",
        analytics_enabled=False,
    ) as application:
        gr.Markdown(
            """
# AI Handwriting Studio

Transform text into handwritten pen trajectories using a
character-conditioned generative AI model trained from scratch.

Generate unique handwriting, adjust its appearance, and
export the result as a PNG image or SVG vector graphic.
"""
        )

        with gr.Row():
            with gr.Column(scale=2):
                text_input = gr.Textbox(
                    label="Enter text",
                    value="Hello World",
                    lines=3,
                    max_lines=3,
                    placeholder="Enter text to generate...",
                    info=(
                        "English letters, digits and spaces. "
                        "Maximum 120 characters. "
                        "Single-line text only."
                    ),
                )

                variation_input = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.5,
                    step=0.05,
                    label="Handwriting variation",
                    info=(
                        "Lower values produce more consistent "
                        "character shapes. Higher values introduce "
                        "more variation."
                    ),
                )

                with gr.Row():
                    seed_input = gr.Number(
                        label="Random seed",
                        value=42,
                        precision=0,
                        minimum=0,
                        maximum=2**31 - 1,
                    )

                    randomize_button = gr.Button(
                        "Randomize seed",
                    )

                with gr.Row():
                    ink_input = gr.ColorPicker(
                        label="Ink color",
                        value="#172554",
                    )

                    stroke_width_input = gr.Slider(
                        minimum=1.0,
                        maximum=5.0,
                        value=2.5,
                        step=0.5,
                        label="Stroke thickness",
                    )

                generate_button = gr.Button(
                    "Generate handwriting",
                    variant="primary",
                )

            with gr.Column(scale=3):
                preview = gr.Image(
                    label="Generated handwriting",
                    type="filepath",
                    interactive=False,
                    height=300,
                )

                with gr.Row():
                    png_download = gr.File(
                        label="Download PNG",
                        interactive=False,
                    )

                    svg_download = gr.File(
                        label="Download SVG",
                        interactive=False,
                    )

                status = gr.Markdown(
                    "Enter text and select Generate handwriting."
                )

        gr.Markdown(
            """
### Example text

- Hello World
- Good Morning
- Artificial Intelligence
- Happy New Year 2027
- The quick brown fox jumps over the lazy dog

### About the model

The application uses a character-conditioned variational
autoencoder trained on human handwriting trajectories.
Character shapes are sampled from a learned latent space,
then composed into words and sentences.

Generated outputs may contain imperfect character shapes.
The application does not reproduce a specific person's
handwriting or provide signature imitation.
All exported handwriting is labeled as AI-generated.
"""
        )

        randomize_button.click(
            fn=randomize_seed,
            inputs=None,
            outputs=seed_input,
        )

        generate_button.click(
            fn=generate_handwriting,
            inputs=[
                text_input,
                variation_input,
                seed_input,
                ink_input,
                stroke_width_input,
            ],
            outputs=[
                preview,
                png_download,
                svg_download,
                status,
            ],
            concurrency_limit=1,
        )

    return application


def main() -> None:
    """Launch the local handwriting application."""
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda"],
        default="mps",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=7860,
    )

    arguments = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    service = HandwritingApplicationService(
        checkpoint_path=CHECKPOINT_PATH,
        statistics_path=STATISTICS_PATH,
        output_directory=OUTPUT_DIRECTORY,
        device=arguments.device,
    )

    print("=== AI HANDWRITING STUDIO ===")
    print("Model checkpoint epoch:",
          service.generator.checkpoint_epoch)
    print("Device:", arguments.device)
    print("Output directory:", OUTPUT_DIRECTORY)

    application = build_application(service)

    application.queue()

    application.launch(
        server_name="127.0.0.1",
        server_port=arguments.port,
        share=False,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
