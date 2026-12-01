
"""Conduct blind character recognition and handwriting transcription.

Review responses are persisted after each submission.
Expected labels are not loaded by the review interface.
"""

import argparse
import json
import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr
from PIL import Image


EVALUATION_DIRECTORY = Path(
    "outputs/final_evaluation"
)

RESPONSE_PATH = (
    EVALUATION_DIRECTORY / "review_responses.json"
)

CHARACTER_DIRECTORY = (
    EVALUATION_DIRECTORY / "blind_character_review"
)

TEXT_DIRECTORY = (
    EVALUATION_DIRECTORY / "blind_text_review"
)

CROPPED_CHARACTER_DIRECTORY = (
    EVALUATION_DIRECTORY / "character_review_samples"
)

CHARACTERS_PER_PAGE = 40

CHARACTER_GRID_ROWS = 8
CHARACTER_GRID_COLUMNS = 5


def load_responses() -> dict:
    """Load saved review responses."""
    return json.loads(
        RESPONSE_PATH.read_text(encoding="utf-8")
    )


def save_responses(responses: dict) -> None:
    """Persist review progress atomically."""
    temporary_path = RESPONSE_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(
            responses,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(RESPONSE_PATH)


def prepare_character_images(
    responses: dict,
) -> None:
    """Extract individual images from randomized character sheets."""
    CROPPED_CHARACTER_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, record in enumerate(
        responses["characters"]
    ):
        page = index // CHARACTERS_PER_PAGE + 1

        cell_index = index % CHARACTERS_PER_PAGE

        row = cell_index // CHARACTER_GRID_COLUMNS
        column = cell_index % CHARACTER_GRID_COLUMNS

        source_path = (
            CHARACTER_DIRECTORY
            / f"review_{page:02d}.png"
        )

        destination = (
            CROPPED_CHARACTER_DIRECTORY
            / f"{record['review_id']}.png"
        )

        with Image.open(source_path) as image:
            width, height = image.size

            cell_width = (
                width / CHARACTER_GRID_COLUMNS
            )

            cell_height = (
                height / CHARACTER_GRID_ROWS
            )

            bounds = (
                round(column * cell_width),
                round(row * cell_height),
                round((column + 1) * cell_width),
                round((row + 1) * cell_height),
            )

            image.crop(bounds).save(destination)


def calculate_progress(
    responses: dict,
) -> tuple[int, int]:
    """Return completed and total review counts."""
    records = (
        responses["characters"]
        + responses["text"]
    )

    completed = sum(
        record["recognized_text"] is not None
        for record in records
    )

    return completed, len(records)


def get_next_sample() -> tuple[
    str | None,
    str,
    str,
    str,
    str,
]:
    """Return the next unanswered review sample."""
    responses = load_responses()

    completed, total = calculate_progress(
        responses
    )

    progress = (
        f"**Review progress: "
        f"{completed}/{total} "
        f"({100 * completed / total:.1f}%)**"
    )

    for group in ("characters", "text"):
        for record in responses[group]:
            if record["recognized_text"] is not None:
                continue

            review_id = record["review_id"]

            if group == "characters":
                image_path = (
                    CROPPED_CHARACTER_DIRECTORY
                    / f"{review_id}.png"
                )

                instruction = (
                    f"### Character review — {review_id}\n"
                    "Enter the single character you recognize. "
                    "Preserve uppercase or lowercase."
                )

            else:
                image_path = (
                    TEXT_DIRECTORY
                    / f"{review_id}.png"
                )

                instruction = (
                    f"### Text review — {review_id}\n"
                    "Transcribe the handwriting as displayed."
                )

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            return (
                str(image_path),
                instruction,
                progress,
                review_id,
                "",
            )

    return (
        None,
        "### Review complete",
        progress,
        "",
        "",
    )


def submit_response(
    review_id: str,
    recognized_text: str,
    unreadable: bool = False,
) -> tuple:
    """Save a response and advance to the next sample."""
    if not review_id:
        return get_next_sample()

    responses = load_responses()

    group = (
        "characters"
        if review_id.startswith("C")
        else "text"
    )

    if unreadable:
        response = ""
    else:
        response = recognized_text.strip()

        if not response:
            raise gr.Error(
                "Enter a response or select Unreadable."
            )

        if (
            group == "characters"
            and len(response) != 1
        ):
            raise gr.Error(
                "Enter exactly one character."
            )

    for record in responses[group]:
        if record["review_id"] == review_id:
            if record["recognized_text"] is not None:
                raise gr.Error(
                    "This sample has already been reviewed."
                )

            record["recognized_text"] = response
            break
    else:
        raise ValueError(
            f"Unknown review ID: {review_id}"
        )

    save_responses(responses)

    return get_next_sample()


def build_review_application() -> gr.Blocks:
    """Build a local blind handwriting review interface."""
    with gr.Blocks(
        title="Handwriting Quality Review",
        analytics_enabled=False,
    ) as application:
        gr.Markdown(
            """
# AI Handwriting Studio — Quality Review

Evaluate the generated handwriting without access to
the intended character or text.

Responses are saved automatically. The application can
be closed and reopened to resume the review.
"""
        )

        progress = gr.Markdown()

        instruction = gr.Markdown()

        image = gr.Image(
            label="Review sample",
            interactive=False,
            height=320,
        )

        response = gr.Textbox(
            label="Recognized handwriting",
            placeholder="Enter your transcription...",
            lines=2,
        )

        review_id = gr.State("")

        with gr.Row():
            unreadable_button = gr.Button(
                "Unreadable",
                variant="secondary",
            )

            submit_button = gr.Button(
                "Save and next",
                variant="primary",
            )

        refresh_button = gr.Button(
            "Refresh saved progress"
        )

        outputs = [
            image,
            instruction,
            progress,
            review_id,
            response,
        ]

        application.load(
            fn=get_next_sample,
            outputs=outputs,
        )

        submit_button.click(
            fn=submit_response,
            inputs=[review_id, response],
            outputs=outputs,
            concurrency_id="review_submission",
            concurrency_limit=1,
        )

        response.submit(
            fn=submit_response,
            inputs=[review_id, response],
            outputs=outputs,
            concurrency_id="review_submission",
            concurrency_limit=1,
        )

        unreadable_button.click(
            fn=lambda sample_id: submit_response(
                sample_id,
                "",
                unreadable=True,
            ),
            inputs=[review_id],
            outputs=outputs,
            concurrency_id="review_submission",
            concurrency_limit=1,
        )

        refresh_button.click(
            fn=get_next_sample,
            outputs=outputs,
        )

    return application


def main() -> None:
    """Prepare review images and launch the local interface."""
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--port",
        type=int,
        default=7861,
    )

    arguments = parser.parse_args()

    responses = load_responses()

    prepare_character_images(responses)

    completed, total = calculate_progress(
        responses
    )

    print("=== HANDWRITING QUALITY REVIEW ===")
    print("Completed samples:", completed)
    print("Total samples:", total)

    application = build_review_application()

    application.queue()

    application.launch(
        server_name="127.0.0.1",
        server_port=arguments.port,
        share=False,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
