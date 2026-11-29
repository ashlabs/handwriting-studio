# AI Handwriting Studio

AI Handwriting Studio is a generative AI application that converts typed text into natural, stylistically varied digital handwriting.

The application generates original pen trajectories using a text-conditioned Transformer trained on human-written handwriting samples, rather than retrieving existing handwriting or rendering conventional fonts.

## Project Objectives

- Generate readable handwriting from user-provided text.
- Produce natural handwriting variations through probabilistic sampling.
- Support reproducible generation using configurable random seeds.
- Provide an interactive interface for generation, customization, and export.
- Evaluate generation quality, diversity, generalization, and limitations.

## Technical Approach

The proposed architecture uses an encoder-decoder Transformer to generate sequential pen movements conditioned on input text.

The generated trajectories represent spatial coordinates, stroke boundaries, and sequence termination. A vector rendering component converts the generated trajectories into visual handwriting.

## Dataset

The project uses the BRown University Stylus Handwriting (BRUSH) dataset, containing human-written handwriting trajectories with corresponding text and character-level alignment annotations.

Preliminary dataset validation produced the following results:

|Metric|Result|
|---|---|
|Original handwriting samples|27,649|
|Valid handwriting samples|27,639|
|Dataset validation success rate|99.96%|
|Distinct writers|170|
|Distinct characters|86|
|Distinct text prompts|2,797|
|Exact duplicate trajectories among valid samples|0|

Dataset source: [BRUSH — Decoupled Style Descriptors](https://github.com/brownvc/decoupled-style-descriptors)

## Technology Stack

- Python
- PyTorch
- NumPy
- Matplotlib
- Jupyter Notebook
- Gradio

## Responsible Use

The application is intended for noncommercial academic research and creative handwriting generation. Signature generation, targeted handwriting impersonation, and deceptive document creation are outside the project scope. The dataset and trained model checkpoints are excluded from public version control pending confirmation of applicable distribution rights.
