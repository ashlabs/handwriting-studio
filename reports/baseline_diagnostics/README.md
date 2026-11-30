# Baseline Model Diagnostic Evidence

## Purpose

This directory contains experimental evidence collected during the development and evaluation of the baseline conditional handwriting Transformer. The baseline model was trained from randomly initialized parameters for three complete epochs using writer-disjoint training and validation partitions. The experiments investigate the discrepancy between improving teacher-forced validation losses and inadequate autoregressive handwriting generation.

## Evidence Organization

|Directory or File|Description|
|---|---|
|`generation_progression/`|Generated handwriting and metadata from the pilot model and full training epochs|
|`termination_thresholds/`|Controlled inference experiments using different stroke and sequence termination thresholds|
|`ground_truth_inspection/`|Ground-truth trajectory reconstruction statistics|
|`text_conditioning/`|Correct, reversed and mismatched text conditioning results|
|`generation_gap/`|Teacher-forced local prediction and autoregressive generation diagnostic statistics|
|`checkpoint_sha256.txt`|SHA-256 fingerprints of the retained baseline model checkpoints|

## Related Training Reports

- `reports/baseline_training/summary.json`
- `reports/baseline_training_pilot/summary.json`
- `reports/training_benchmark_pilot/summary.json`

## Principal Findings

- The baseline model demonstrates improving teacher-forced trajectory likelihood.
- Stroke and sequence termination predictions exhibit low precision.
- Adjusting termination thresholds affects stroke continuity and generated sequence length but does not resolve text adherence.
- Ground-truth trajectory inspection supports the correctness of the coordinate representation, orientation and stroke reconstruction.
- Text conditioning ablation demonstrates sensitivity to input text, with a larger contribution from sequence termination loss than coordinate likelihood.
- Autoregressive generation fails to reproduce recognizable requested text across the inspected validation samples.

These findings motivate the investigation of explicit character alignment supervision and character-conditioned trajectory generation.

## Reproducibility

The baseline architecture, training configuration, generation configuration, diagnostic scripts and aggregate reports are retained in the repository. Trained checkpoints, raw datasets, processed datasets and temporary diagnostic outputs are excluded from version control. Ground-truth handwriting comparison images remain local pending confirmation of applicable dataset redistribution conditions. The testing partition is reserved for final model evaluation and was not used in these diagnostic experiments.

## Limitations

The diagnostic experiments are exploratory and do not constitute a formal handwriting recognition or human readability evaluation. The baseline model does not satisfy the intended handwriting readability and text adherence requirements. Successful sequence termination alone does not establish successful completion of the requested text.