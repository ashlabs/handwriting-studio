# Baseline Model Evaluation

## 1. Objective

The baseline experiment evaluates the feasibility of generating handwriting trajectories from character-level text conditioning using an autoregressive Transformer trained from randomly initialized parameters. The experiment establishes a reference implementation, validates the training and inference infrastructure, and identifies limitations requiring further model development.

## 2. Model and Training Configuration

| Parameter                          | Value                                   |
| ---------------------------------- | --------------------------------------- |
| Architecture                       | Conditional encoder-decoder Transformer |
| Trainable parameters               | 1,210,942                               |
| Model dimension                    | 128                                     |
| Encoder layers                     | 2                                       |
| Decoder layers                     | 3                                       |
| Attention heads                    | 4                                       |
| Feedforward dimension              | 512                                     |
| Gaussian mixture components        | 10                                      |
| Dropout                            | 0.1                                     |
| Optimizer                          | AdamW                                   |
| Learning rate                      | 0.0003                                  |
| Weight decay                       | 0.01                                    |
| Maximum gradient norm              | 1.0                                     |
| Batch size                         | 8                                       |
| Stroke-end positive class weight   | 10                                      |
| Sequence-end positive class weight | 100                                     |
| Random seed                        | 42                                      |
| Execution device                   | Apple Metal Performance Shaders         |
| Completed full training epochs     | 3                                       |
| Optimizer updates                  | 8,313                                   |

The model predicts correlated bivariate Gaussian mixtures for coordinate displacements and binary logits for stroke and sequence termination.

## 3. Dataset Partitions

|Partition|Samples|Writers|Usage|
|---|---|---|---|
|Training|22,162|136|Parameter optimization|
|Validation|2,747|17|Model selection and diagnostics|
|Testing|2,726|17|Reserved for final evaluation|

Writer-disjoint partitions prevent handwriting samples from the same writer from appearing across primary dataset partitions. The testing partition was not used for baseline model selection, threshold experiments or model-quality diagnostics.

## 4. Computational Feasibility

A bounded benchmark consisting of 300 training batches and 50 validation batches established the feasibility of local model training.

|Metric|Benchmark result|
|---|---|
|Training samples|2,400|
|Training trajectory points|682,291|
|Training duration|17.30 seconds|
|Training samples per second|138.74|
|Training trajectory points per second|39,440.87|
|Estimated full epoch duration|2.68 minutes|

The first full training epoch completed training and validation in approximately 116.34 seconds, excluding checkpoint and initialization overhead. The observed performance supports continued local model experimentation without requiring external accelerator infrastructure.

## 5. Training Results

### 5.1 Loss Progression

|Metric|Epoch 1|Epoch 2|Epoch 3|
|---|---|---|---|
|Training total loss|0.927806|-0.667419|-1.088276|
|Validation total loss|-0.063611|-0.854488|-0.901878|
|Validation coordinate NLL|-1.641089|-2.336444|-2.212000|
|Validation stroke BCE|1.063288|1.030950|0.975878|
|Validation sequence BCE|0.514190|0.451006|0.334243|

Epoch 3 achieved the lowest aggregate validation loss and was selected as the baseline checkpoint. Negative coordinate negative log-likelihood values are permissible for continuous probability density models. The aggregate validation objective improved across all three epochs, although coordinate likelihood deteriorated between epochs 2 and 3.

### 5.2 Termination Classification

|Metric|Epoch 1|Epoch 2|Epoch 3|
|---|---|---|---|
|Stroke precision|0.1209|0.1155|0.1345|
|Stroke recall|0.3055|0.6656|0.7278|
|Stroke F1|0.1733|0.1968|0.2271|
|Sequence precision|0.0209|0.0198|0.0304|
|Sequence recall|0.6502|0.9013|0.8959|
|Sequence F1|0.0405|0.0388|0.0587|

The termination classifiers demonstrate increasing sensitivity to positive events but insufficient precision at the initial probability threshold of 0.5. The positive class weighting used during training motivates further investigation of inference threshold selection.

### 5.3 Numerical Stability

|Metric|Epoch 1|Epoch 2|Epoch 3|
|---|---|---|---|
|Mean pre-clipping gradient norm|167.31|269.68|296.60|
|Maximum pre-clipping gradient norm|800.66|885.11|954.37|
|Gradient clipping frequency|100%|100%|100%|
|Validation mean Gaussian standard deviation|0.3745|0.3278|0.2951|
|Validation lower-bound saturation|0.23%|1.84%|1.93%|

Training completed with finite losses and gradient norms. Increasing gradient magnitudes and Gaussian scale saturation indicate potential optimization and distribution concentration concerns. These observations do not independently establish numerical instability or widespread variance collapse.

## 6. Autoregressive Generation Results

The baseline model was evaluated using the prompt "Hello World" with a fixed random seed.

|Model|Temperature|Points|Strokes|Natural Termination|
|---|---|---|---|---|
|Pilot|0.8|256|1|No|
|Epoch 1|0.8|195|12|Yes|
|Epoch 3|0.8|82|22|Yes|
|Epoch 3|0.2|82|22|Yes|

The pilot generation used a maximum length of 256 points. Full-epoch generation experiments used a maximum length of 1,024 points. Additional training improved aspects of trajectory structure and termination behavior. However, none of the inspected outputs convincingly reproduced the requested text. Reducing sampling temperature did not resolve the character formation problem.

Representative generated outputs and execution metadata are retained under `reports/baseline_diagnostics/generation_progression/`.

## 7. Diagnostic Experiments

### 7.1 Termination Threshold Sensitivity

The epoch 3 checkpoint was evaluated using different stroke and sequence termination thresholds while retaining the prompt, random seed and temperature.

|Experiment|Stroke Threshold|Sequence Threshold|Generated Points|Generated Strokes|
|---|---|---|---|---|
|Baseline|0.5|0.5|82|22|
|A|0.8|0.5|211|9|
|B|0.5|0.9|98|27|
|C|0.8|0.9|500|9|
|D|0.9|0.95|1,024|1|

Increasing the stroke termination threshold improved stroke continuity in some outputs. Excessively restrictive termination thresholds resulted in uncontrolled trajectory generation. Experiment A produced the most promising visual structure in this exploratory comparison, but did not achieve recognizable requested text. The evaluated thresholds are diagnostic settings rather than calibrated production parameters.

### 7.2 Ground-Truth Trajectory Reconstruction

Eight validation samples were reconstructed from normalized model-ready trajectory features. Visual inspection confirmed that screen-coordinate orientation correctly represented the inspected handwriting samples. Stroke separation, coordinate reconstruction and aspect ratio were preserved. No fundamental preprocessing or rendering defect was identified in these samples.

### 7.3 Text Conditioning Ablation

The complete validation partition was evaluated under correct, reversed and mismatched text conditions while preserving ground-truth decoder inputs and trajectory targets.

|Condition|Coordinate NLL|Stroke BCE|Sequence BCE|Total Loss|
|---|---|---|---|---|
|Correct text|-2.212000|0.975878|0.334243|-0.901878|
|Reversed text|-2.196018|0.993578|0.383795|-0.818644|
|Mismatched text|-2.167336|1.018804|0.482445|-0.666087|

Incorrect text increased validation losses, demonstrating sensitivity to the supplied character sequence. Approximately 63% of the total loss increase in the mismatched-text condition originated from sequence termination loss. The comparatively smaller coordinate likelihood change is consistent with substantial reliance on ground-truth trajectory history during teacher-forced prediction. This result does not directly measure character alignment or establish the degree of conditioning during autoregressive generation.

### 7.4 Teacher-Forced and Autoregressive Prediction Gap

Six validation samples were evaluated using ground-truth reconstruction, teacher-forced local movement prediction and independent autoregressive generation.

|Metric|Ground Truth|Autoregressive|
|---|---|---|
|Total trajectory points|1,506|1,579|
|Total strokes|121|35|
|Mean points per sample|251.0|263.2|
|Mean strokes per sample|20.17|5.83|
|Aggregate points per stroke|12.45|45.11|

All six autoregressive outputs terminated naturally. However, none convincingly reproduced the requested text during visual inspection. Teacher-forced local predictions frequently followed the reference geometry. These predictions were anchored to ground-truth positions and used ground-truth stroke boundaries, so their appearance does not establish independent handwriting reconstruction capability. The observed generation gap is consistent with autoregressive error accumulation and inadequate character-level conditioning.

## 8. Implementation Validation

The baseline implementation includes validated components for:

- Character tokenization and trajectory normalization.
- Length-aware batching and attention masking.
- Transformer-based probabilistic trajectory prediction.
- Gaussian mixture likelihood and termination losses.
- Training and validation execution.
- Checkpoint persistence and epoch-level resumption.
- Seeded autoregressive trajectory generation.
- SVG and PNG rendering and export.

The complete automated regression suite contains 381 passing tests. Implementation correctness and successful pipeline execution do not independently establish generative output quality.

## 9. Limitations

The baseline model does not satisfy the intended handwriting readability or text adherence requirements.

The principal observed limitations are:

- Inadequate character formation during independent generation.
- Low termination classification precision.
- Sensitivity to termination thresholds.
- Increasing gradient magnitudes.
- Emerging Gaussian scale concentration.
- Limited evidence of strong coordinate conditioning on input text.
- A substantial gap between teacher-forced prediction and autoregressive generation.

The visual experiments are exploratory and use limited prompts and random seeds. A formal human readability evaluation has not yet been conducted.

## 10. Proposed Model Improvement

The BRUSH dataset includes character-level trajectory alignment annotations that are not currently incorporated into model-ready training features.

The proposed next iteration investigates explicit character alignment supervision and character-conditioned trajectory prediction.

The intended improvement retains the Transformer-based generative architecture, probabilistic trajectory prediction, seeded sampling and rendering infrastructure.

Before implementation, alignment annotations will be audited to determine character coverage, progression behavior, skipped positions and nonmonotonic transitions.

The resulting architecture will be selected based on the observed dataset characteristics rather than assuming strictly monotonic handwriting progression.

## 11. Conclusion

The baseline experiment establishes the computational feasibility and implementation correctness of a conditional autoregressive handwriting generation pipeline. Teacher-forced validation losses improved across three complete training epochs, but independently generated handwriting remained illegible. Diagnostic experiments identified termination sensitivity, limited coordinate conditioning and a substantial generation gap as important areas for improvement. These findings motivate the investigation of explicit character alignment supervision while preserving the baseline as a reproducible comparison model.