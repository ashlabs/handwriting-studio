# Handwriting Generation Model

## 1. Model Overview

AI Handwriting Studio uses a conditional autoregressive encoder-decoder Transformer to generate handwriting trajectories from input text. The model learns character representations, sequential pen movements, stroke termination, and handwriting sequence termination directly from training data. A Mixture Density Network (MDN) predicts probability distributions over continuous pen movements, enabling stochastic trajectory generation. All trainable model parameters are initialized from scratch. No pretrained generative model weights are used.

## 2. Architecture

The model consists of five trainable components:

- Character embedding.
- Trajectory feature projection.
- Transformer text encoder.
- Autoregressive Transformer decoder.
- Mixture Density Network output head.
    

The encoder constructs contextual representations of input text. The decoder combines preceding trajectory information with encoded text using causal self-attention and cross-attention. Fixed sinusoidal positional encoding is applied to both text and trajectory representations. The probabilistic output head predicts correlated bivariate Gaussian mixture parameters and binary termination logits.

## 3. Architecture Configuration

|Parameter|Value|
|---|---|
|Vocabulary size|89|
|Supported characters|86|
|Model dimension|128|
|Encoder layers|2|
|Decoder layers|3|
|Attention heads|4|
|Attention head dimension|32|
|Feed-forward dimension|512|
|Dropout|0.1|
|Maximum text token length|26|
|Maximum trajectory length|1,024|
|Gaussian mixture components|10|
|Probabilistic output dimension|62|

Architecture settings are stored in `configs/model_baseline.json`. The Transformer uses pre-normalization, GELU activation, residual connections, and batch-first tensor representations.

## 4. Model Parameters

|Component|Trainable parameters|
|---|---|
|Character embedding|11,392|
|Trajectory projection|768|
|Transformer encoder|396,800|
|Transformer decoder|793,984|
|Mixture Density Network|7,998|
|Total|1,210,942|

Sinusoidal positional encoding contains no trainable parameters.

## 5. Input and Output Representations

|Representation|Shape|
|---|---|
|Text tokens|(B, S)|
|Decoder inputs|(B, T, 5)|
|Encoder memory|(B, S, 128)|
|Decoder representations|(B, T, 128)|
|Raw probabilistic outputs|(B, T, 62)|
|Ground-truth trajectory targets|(B, T, 4)|

B denotes batch size, S denotes text sequence length, and T denotes trajectory sequence length. The five decoder input features consist of horizontal displacement, vertical displacement, stroke-end indicator, sequence-end indicator, and sequence-start indicator. The four trajectory target features exclude the sequence-start indicator.

## 6. Attention and Information Isolation

The Transformer uses Boolean source padding, target padding, memory padding, and causal attention masks.

Behavioral regression tests verify:

- Future trajectory information isolation.
- Historical trajectory dependency.
- Text conditioning.
- Encoder padding isolation.
- Cross-attention padding isolation.
- Decoder padding isolation.
- Prefix consistency.
- Batch sample independence.

All eight behavioral tests passed on both CPU and MPS.

## 7. Probabilistic Trajectory Prediction

Each decoder position predicts ten correlated bivariate Gaussian mixture components. Each component contains a mixture logit, two coordinate means, two log standard deviations, and a coordinate correlation parameter. Two additional logits represent stroke termination and sequence termination. Mixture probabilities are normalized using softmax. Log standard deviations are constrained to the interval from -5 to 3. Correlations are constrained to the interval from -0.95 to 0.95. The output head preserves raw mixture and termination logits for numerically stable loss calculations.

## 8. Training Objective

The combined objective consists of:

- Gaussian mixture negative log-likelihood for coordinate displacement.
- Binary cross-entropy with logits for stroke termination.
- Binary cross-entropy with logits for sequence termination.

Gaussian mixture likelihood calculations operate in logarithmic space. Padded positions are excluded from all loss components. Deterministic initial zero displacements are excluded from coordinate likelihood evaluation. Each loss component is normalized by its number of applicable trajectory positions.

Loss configurations are stored in:

- `configs/loss_baseline.json`
- `configs/loss_weighted.json`

## 9. Optimization Validation

Initial optimization was validated using AdamW on an Apple Silicon MPS device with Float32 precision.

| Parameter             | Value  |
| --------------------- | ------ |
| Learning rate         | 0.0003 |
| Weight decay          | 0.01   |
| Maximum gradient norm | 1.0    |
| Initial batch size    | 8      |
| Random seed           | 42     |

The first optimization step produced finite gradients across all 87 trainable parameter tensors and updated every major model component. The gradient norm decreased from 6.390564 to approximately 1.0 following clipping. Fixed-batch evaluation loss decreased from 4.180714 to 3.839468 after the first parameter update. All twelve optimization acceptance checks passed.

## 10. Small-Batch Learning Experiments

Three controlled diagnostic experiments evaluated the model's ability to learn a fixed collection of eight training samples containing 2,088 trajectory points. Each experiment used a freshly initialized model, disabled dropout, and retained the same architecture, optimizer, learning rate, and gradient clipping configuration.

### 10.1 Experimental Results

|Metric|Unweighted|Weighted|Weighted Extended|
|---|---|---|---|
|Optimization steps|300|300|1,000|
|Stroke-end positive weight|1|10|10|
|Sequence-end positive weight|1|100|100|
|Final coordinate NLL|-1.038761|-1.433870|-1.523752|
|Stroke-end F1|0.000000|0.374429|0.906752|
|Sequence-end F1|0.000000|0.941176|0.941176|
|Numerical acceptance checks|9/9|9/9|9/9|

### 10.2 Findings

The unweighted objective successfully learned coordinate distributions but failed to detect termination events at the classification threshold of 0.5. Positive-class weighting substantially improved sequence termination and partially improved stroke termination. Extending the weighted experiment to 1,000 optimization steps improved stroke-end classification to an F1 score of 0.906752. Both termination classifiers achieved 100% recall on the fixed diagnostic batch. The extended experiment satisfied all established diagnostic classification targets.

### 10.3 Reproduction

Execute the experiments from the project root:

```
python scripts/overfit_small_batch.py \
    --steps 300 \
    --loss-config configs/loss_baseline.json \
    --report-path reports/small_batch_overfitting/unweighted/summary.json

python scripts/overfit_small_batch.py \
    --steps 300 \
    --loss-config configs/loss_weighted.json \
    --report-path reports/small_batch_overfitting/weighted/summary.json

python scripts/overfit_small_batch.py \
    --steps 1000 \
    --loss-config configs/loss_weighted.json \
    --report-path reports/small_batch_overfitting/weighted_extended/summary.json
```

Aggregate metrics and optimization histories are retained in the respective experiment reports. Exact numerical reproduction across independent hardware executions is not guaranteed.

### 10.4 Limitations

The experiments measure teacher-forced learning capacity on a fixed training batch. They do not establish generalization, handwriting readability, or autoregressive generation quality. Increasing gradient magnitudes and fluctuations in coordinate negative log-likelihood were observed during extended optimization. Gaussian distribution scales, gradient norms, and validation performance require monitoring during full-dataset training. Weighted termination predictions require operating-threshold evaluation before deployment.

## 11. Initial Full-Dataset Training Decisions

The existing Transformer architecture is retained. Initial full-dataset training will use stroke-end and sequence-end positive-class weights of 10 and 100, respectively. Dropout will be restored to 0.1. AdamW and global gradient norm clipping will be retained. Validation-based checkpoint selection will be used to reduce dependence on final-epoch performance. These settings represent initial experimental choices rather than optimized hyperparameters.

## 12. Implementation Structure

|Module|Responsibility|
|---|---|
|`model_configuration.py`|Architecture configuration and validation|
|`positional_encoding.py`|Fixed sinusoidal positional encoding|
|`handwriting_transformer.py`|Transformer encoder and decoder|
|`mixture_density_head.py`|Probabilistic trajectory parameters|
|`handwriting_model.py`|Integrated conditional generation model|
|`trajectory_loss.py`|Masked probabilistic training objective|

All modules are located under `src/handwriting_studio/`.

## 13. Automated Testing

The complete regression suite contains 269 passing tests.

Execute the suite using:

```
python -m pytest -q
```

The tests cover data engineering, attention behavior, model configuration, positional encoding, probability distribution constraints, mathematical likelihood references, loss masking, positive-class weighting, gradient propagation, and CPU/MPS optimization.

## 14. References

1. Vaswani, A., et al. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
2. Bishop, C. M. (1994). Mixture Density Networks. Aston University, Technical Report NCRG/94/004.
3. Graves, A. (2013). Generating Sequences With Recurrent Neural Networks. [https://arxiv.org/abs/1308.0850](https://arxiv.org/abs/1308.0850)
4. Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. [https://arxiv.org/abs/1711.05101](https://arxiv.org/abs/1711.05101)
5. PyTorch Documentation. Transformer, probability distributions, optimization, and binary cross-entropy with logits. [https://docs.pytorch.org/docs/stable/](https://docs.pytorch.org/docs/stable/)
