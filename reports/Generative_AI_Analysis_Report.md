# AI Handwriting Studio

## Generative AI Analysis Report

**Author:** Ashwin Parthasarathy
**Date:** December 1, 2026

## 1. Overview

AI Handwriting Studio generates synthetic handwritten text from a user-provided string. Its purpose is to produce variable pen trajectories that can be rendered as handwritten images and vector graphics, rather than selecting glyphs from a conventional font. The application supports English uppercase and lowercase letters, digits, and spaces, with a maximum input length of 120 characters on a single line.

The final model is a character-conditioned variational autoencoder (CVAE), implemented and trained in PyTorch using human handwriting from the BRown University Stylus Handwriting (BRUSH) dataset (Kotani et al., 2020). A variational autoencoder learns a probabilistic latent representation from which new samples can be generated (Kingma & Welling, 2014). In this project, the latent representation captures variation in character geometry and stroke structure, and character identity conditions the decoder.

The trained model is integrated into a local Gradio application. Users can enter text, adjust handwriting variation, specify a random seed, select ink color and stroke thickness, and export the generated result in PNG or SVG format. The application is intended for creative and educational demonstrations, not authentic document reproduction or writer impersonation.

The evaluation demonstrates reliable structural generation and reproducibility, but isolated character readability remains below the intended target. The resulting system is a working generative prototype rather than a production-ready handwriting generator.

### Figure 1. End-to-end application workflow

```mermaid
flowchart TD
    A[BRUSH handwriting records] --> B[Dataset audit and validation]
    B --> C[Writer-disjoint partitioning]
    C --> D[Character extraction from alignments]
    D --> E[Resampling and normalization]
    E --> F[Character-level CVAE training]
    F --> G[Best checkpoint selection]
    G --> H[Character-specific latent statistics]
    H --> I[Text composition engine]
    I --> J[Gradio application]
    J --> K[PNG and SVG exports]
    G --> L[Automated and human evaluation]
```

## 2. Dataset or Prompt Description

### 2.1 Data source and preparation

The BRUSH dataset was obtained from the research project accompanying *Generating Handwriting via Decoupled Style Descriptors* (Kotani et al., 2020). The official project website and repository provide the dataset and describe its structure:

- Project website: https://dsd.cs.brown.edu/
- Dataset repository: https://github.com/brownvc/decoupled-style-descriptors

The refined dataset archive contains human-written pen trajectories organized by writer, associated text, stroke-ending indicators, and character-level alignment information. These annotations make it possible to extract individual characters from longer handwriting sequences. The source is appropriate for representation learning because it preserves the spatial and sequential structure of handwriting rather than only its rasterized appearance.

The local dataset audit identified 27,649 original handwriting records from 170 writers. After validation and selection of the resampled representation, 27,635 records were eligible for partitioning. Validation checked coordinate finiteness, pen-state values, alignment consistency, and coverage of non-space characters.

### Figure 2. Dataset preparation pipeline

```mermaid
flowchart LR
    A[Original BRUSH records\n27,649] --> B[Trajectory validation]
    B --> C[Eligible records\n27,635]
    C --> D[Writer-disjoint partitioning]
    D --> E[Training\n22,162 records\n136 writers]
    D --> F[Validation\n2,747 records\n17 writers]
    D --> G[Testing\n2,726 records\n17 writers]
    E --> H[Character extraction]
    F --> H
    H --> I[Character trajectories]
    I --> J[Resample to 48 points]
    J --> K[Normalize coordinates and stroke endings]
    K --> L[CVAE-ready character dataset]
```

### 2.2 Writer-disjoint partitioning

Records were partitioned by writer to prevent samples from the same writer appearing in multiple partitions. This reduces the risk that validation performance reflects familiarity with individual writing styles.

| Partition | Handwriting records | Writers | Character trajectories used by CVAE |
|---|---:|---:|---:|
| Training | 22,162 | 136 | 312,351 |
| Validation | 2,747 | 17 | 38,431 |
| Testing | 2,726 | 17 | Not used |
| Total | 27,635 | 170 | 350,782 |

The final CVAE was trained and selected using the training and validation partitions. The testing partition was not used for CVAE fitting or checkpoint selection. Final generation evaluation instead used separately specified prompts and random seeds; it should not be confused with reconstruction evaluation on the held-out writer test partition.

### 2.3 Character extraction and preprocessing

Character-level alignment annotations identify the trajectory points associated with each letter or digit. Original stroke boundaries and discontinuities in the selected points are preserved. Each extracted character is transformed into a fixed-length representation through stroke-wise arc-length interpolation, bounding-box centering, and uniform spatial scaling.

Each character is represented by a 48 × 3 array containing normalized horizontal coordinates, vertical coordinates, and binary stroke-ending indicators. Uniform scaling preserves aspect ratio, while resampling provides a consistent input and output dimensionality. Spaces are handled by the composition engine rather than learned as drawable characters.

The resulting training and validation datasets contain all 62 supported character classes. Training class counts range from 400 to 19,997 samples, while validation class counts range from 50 to 2,467. Class-balanced sampling was therefore used during training; validation retained its original distribution.

This preprocessing approach simplifies character generation, but it also discards information about absolute character dimensions, timing, and relationships with adjacent characters. Fixed-length resampling can reduce small stroke details, especially in complex characters.

## 3. Model Design and Training Approach

### 3.1 Architecture selection

Development initially explored a text-conditioned autoregressive Transformer. Although teacher-forced predictions learned local trajectory patterns, free-running generation suffered from accumulated coordinate errors and unreliable sequence termination. An alignment-guided Transformer introduced explicit character-position conditioning, but readable character formation remained inconsistent after extended training.

The final CVAE addresses these observed limitations by generating an entire character trajectory in one decoder pass. The architecture trades word-level sequence modeling for reliable structural completion and direct control of latent variation. The earlier architectures and the final model have different training objectives, so their loss values are not directly comparable.

### 3.2 Conditional variational autoencoder

The encoder receives a flattened 48 × 3 character trajectory and a learned 32-dimensional character embedding. Its fully connected layers produce a 32-dimensional latent mean and log variance. The reparameterization technique allows stochastic latent sampling to remain differentiable during training (Kingma & Welling, 2014):

$$z = \mu + \exp(\tfrac{1}{2}\log\sigma^2)\odot\epsilon, \qquad \epsilon\sim\mathcal{N}(0,I).$$

The decoder receives the sampled latent vector together with the character embedding. It generates normalized coordinates through a hyperbolic tangent output and separate stroke-ending logits.

### Figure 3. CVAE architecture

```mermaid
flowchart TD
    A[Character trajectory\n48 x 3] --> B[Flatten]
    C[Character ID\n62 classes] --> D[Embedding\n32-d]
    B --> E[Encoder MLP\n176 -> 512 -> 256]
    D --> E
    E --> F[Latent mean mu\n32-d]
    E --> G[Latent log variance\n32-d]
    F --> H[Reparameterization]
    G --> H
    H --> I[Sampled latent z\n32-d]
    D --> J[Concatenate z and embedding\n64-d total]
    I --> J
    J --> K[Decoder MLP\n64 -> 256 -> 512]
    K --> L[Coordinate output\n48 x 2]
    K --> M[Stroke-end logits\n48]
```

| Component | Configuration |
|---|---|
| Character vocabulary | 62 classes |
| Input trajectory | 48 points × 3 features |
| Character embedding | 32 dimensions |
| Encoder | 176 → 512 → 256 |
| Latent distribution | 32-dimensional Gaussian |
| Decoder | 64 → 256 → 512 |
| Coordinate output | 48 × 2, Tanh |
| Stroke-ending output | 48 logits |
| Trainable parameters | 465,552 |

Layer normalization and GELU activations are used in the hidden network. Character conditioning separates the requested character identity from the stochastic variation represented by the latent vector. The implementation is a project-specific CVAE, not a reproduction of the BRUSH authors' model.

### 3.3 Training objective and configuration

The training objective combines coordinate reconstruction, stroke-ending prediction, and latent regularization:

$$\mathcal{L}=\mathcal{L}_{\mathrm{coord}}+0.25\mathcal{L}_{\mathrm{stroke}}+\beta\mathcal{L}_{\mathrm{KL}}.$$

Coordinate reconstruction uses mean squared error. Stroke-ending prediction uses binary cross-entropy with a positive-class weight of 5 to account for the relatively infrequent stroke-ending events. KL divergence regularizes the posterior toward a standard normal distribution, following the variational autoencoder formulation (Kingma & Welling, 2014). The KL weight increases during the first ten epochs to a final value of 0.001. The weighted reconstruction objective is a practical adaptation for the trajectory representation rather than an unmodified variational lower bound.

| Training setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 256 |
| Maximum gradient norm | 5.0 |
| Training epochs | 100 |
| Optimization updates | 122,100 |
| Training seed | 42 |
| Execution device | Apple MPS |

### Figure 4. Training procedure

```mermaid
flowchart TD
    A[Training character batch] --> B[Encoder]
    B --> C[Latent mean and log variance]
    C --> D[Reparameterized latent sample]
    D --> E[Decoder]
    E --> F[Predicted coordinates]
    E --> G[Predicted stroke endings]
    F --> H[Coordinate MSE]
    G --> I[Stroke BCE]
    C --> J[KL divergence]
    H --> K[Weighted total loss]
    I --> K
    J --> K
    K --> L[Backpropagation]
    L --> M[AdamW update]
    M --> N[Validation loss and checkpoint selection]
```

Training used class-balanced sampling with replacement. Validation used a writer-disjoint partition and checkpoint selection based on loss calculated at the final KL weight. The notebook also verifies an independent optimization step using actual training data, including finite gradients and successful parameter updates.

### 3.4 Training results

The loss curves show decreasing training and validation losses after the early training period. The notebook reports fixed-weight losses to allow comparisons during KL warmup. Epoch 95 was selected because it achieved the lowest validation loss, even though epoch 100 achieved marginally better coordinate reconstruction.

| Metric | Epoch 95 (selected) | Epoch 100 |
|---|---:|---:|
| Training loss | 0.018562 | 0.018495 |
| Validation loss | 0.020221 | 0.020249 |
| Validation coordinate MSE | 0.007987 | 0.007899 |
| Macro coordinate MSE | 0.008630 | 0.008532 |
| Stroke-ending precision | 96.94% | 96.37% |
| Stroke-ending recall | 98.49% | 98.33% |
| Stroke-ending F1 | 97.71% | 97.34% |

### Figure 5. Training and validation loss

![Training and validation loss across 100 epochs](figures/training_loss.png)

*Fixed-weight training and validation loss across 100 epochs. The epoch 95 checkpoint was selected based on minimum validation loss.*

Training and validation use different sampling distributions, so the difference between their losses cannot be attributed solely to overfitting. Furthermore, these reconstruction metrics do not directly measure whether newly sampled characters are readable. Generation quality was evaluated separately.

### 3.5 Latent sampling and text composition

Initial generation using a standard normal prior produced some distorted characters. To improve consistency, the final generator estimates a class-specific latent distribution from encoded training characters for each supported class. During inference, each character is sampled from:

$$z_c = \mu_c + \alpha L_c\epsilon, \qquad \epsilon\sim\mathcal{N}(0,I),$$

where $\mu_c$ is the empirical latent mean for class $c$, $L_c$ is the Cholesky factor of the estimated covariance and $\alpha$ is the user-controlled variation scale. Covariance estimation includes both the posterior variance and variation in posterior means. No validation or test trajectories are used to estimate these distributions.

Sampling experiments compared the standard normal prior with character-specific distributions at different scales. Character-specific sampling at a scale of 0.5 was selected as a practical balance between variation and shape consistency based on visual diagnostics. It is a generation-time adjustment, not an additional training stage.

The composition engine positions generated characters according to baseline, relative height, descender depth, width constraints, and spacing rules. It preserves stroke boundaries and produces a combined trajectory that is rendered directly into PNG and SVG outputs. These layout rules are deterministic; the character geometry itself is generated by the neural decoder.

### Figure 6. Inference and text composition

```mermaid
flowchart LR
    A[Input text string] --> B[Split into characters]
    B --> C[Skip drawable generation for spaces]
    B --> D[For each drawable character]
    D --> E[Look up character class statistics]
    E --> F[Sample latent vector\ncontrolled by seed and variation scale]
    F --> G[CVAE decoder]
    G --> H[Character trajectory\n48 x 3]
    H --> I[Denormalize and position on baseline]
    I --> J[Compose word and line trajectory]
    C --> J
    J --> K[Render PNG]
    J --> L[Render SVG]
    J --> M[Return trajectory metadata]
```

## 4. Output Evaluation and Interpretation

### 4.1 Evaluation methodology

The release evaluation used the frozen epoch 95 checkpoint and fixed generation settings. Four evaluation seeds were used across all 62 character classes, producing 248 isolated characters. Three evaluation seeds were used across 20 complete text prompts, producing 60 text samples. These complete prompts were checked against the normalized training and validation text manifests.

The evaluation separates structural validity, reproducibility, exact training-sample matching, and human readability because each measures a different property. In particular, the source handwriting research illustrates the importance of evaluating generated handwriting quality and variability rather than relying only on training objectives (Kotani et al., 2020).

### Figure 7. Evaluation structure

```mermaid
flowchart TD
    A[Frozen epoch 95 checkpoint] --> B[Automated evaluation]
    A --> C[Human readability evaluation]
    B --> D[62 character classes x 4 seeds]
    B --> E[20 text prompts x 3 seeds]
    D --> F[Structural validity]
    D --> G[Exact-match search]
    D --> H[Seed reproducibility]
    E --> I[Completion and export checks]
    E --> J[Latency measurements]
    C --> K[Randomized review images]
    K --> L[Character recognition accuracy]
    K --> M[Text CER and WER]
```

### 4.2 Automated evaluation

| Metric | Result |
|---|---:|
| Supported character classes evaluated | 62/62 |
| Structurally valid individual character trajectories | 248/248 (100%) |
| Structurally valid text generations | 60/60 (100%) |
| Previously unseen complete prompts | 20/20 |
| Same-seed reproducibility | 10/10 |
| Different-seed trajectory variation | 10/10 |
| Exact same-class training trajectory matches | 0/1,736 |
| Mean generation and composition latency | 2.86 ms |
| Maximum generation and composition latency | 4.53 ms |
| PNG and SVG exports | 60 each |

The model met the structural validity and completion objectives within the evaluated suite. Completion is structural: fixed-length character decoding and explicit final stroke boundaries prevent the indefinite continuation observed in autoregressive experiments. It does not establish semantic correctness.

The exact-match comparison found no evaluated character trajectories identical to same-class training trajectories in the normalized float32 representation. This provides limited evidence against exact copying; it does not establish that all outputs are original or rule out near-duplicate memorization. Similarly, different seeds produced numerically distinct trajectories, but this does not establish that the differences are always perceptually meaningful.

The latency measurements exclude image rendering and file export and reflect the local evaluation environment only.

### 4.3 Human readability assessment

The human review presented randomized individual characters and composed text with expected labels hidden. Recognition responses were compared with the recorded answer key. Character accuracy measures exact isolated-character recognition. Text character error rate (CER) and word error rate (WER) are aggregate Levenshtein edit distances divided by the corresponding reference character and word counts. Character counts include spaces.

| Metric | Case-sensitive | Case-insensitive |
|---|---:|---:|
| Isolated character recognition accuracy | 60.89% (151/248) | 74.19% (184/248) |
| Text character error rate | 1.13% | 0.65% |
| Text word error rate | 5.81% | 3.10% |
| Exact text transcription rate | 76.67% (46/60) | 86.67% (52/60) |

Thirty-six isolated character samples were marked unreadable. Case-sensitive text transcription contained 19 character edits across 1,686 reference characters and 15 word edits across 258 reference words.

The original isolated-character recognition target of 90% was not achieved. Text transcription was substantially stronger than isolated character recognition, but the two tasks are not directly equivalent. Relative character heights, spacing, and linguistic context may help a reviewer recognize or infer intended characters.

### 4.4 Qualitative observations and failure cases

The notebook displays generated examples including “Hello World,” “Good Morning,” “Artificial Intelligence,” and “Happy New Year 2027,” as well as comparisons of the same text under different random seeds and variation scales. These examples demonstrate that the model generates complete text layouts with varying character shapes rather than merely applying a fixed font. Increasing variation can also introduce shape distortions, so diversity and readability are competing objectives.

### Figure 8. Representative generated handwriting

![Hello World](figures/generated_example_01.png)

![Artificial Intelligence](figures/generated_example_03.png)

![Happy New Year 2027](figures/generated_example_04.png)

*Representative model-generated handwriting demonstrating
different input lengths, uppercase and lowercase characters,
digits, and spatial composition.*

### Figure 9. Seed-controlled handwriting variation

**Seed: 42**

![Handwriting generated with seed 42](figures/seed_42.png)

**Seed: 123**

![Handwriting generated with seed 123](figures/seed_123.png)

**Seed: 456**

![Handwriting generated with seed 456](figures/seed_456.png)

*Identical input text and variation scale (0.5), with different
random seeds. Changes in character geometry demonstrate
stochastic generation.*

### Figure 10. Effect of latent variation scale

**Variation: 0.25**

![Handwriting with variation 0.25](figures/variation_025.png)

**Variation: 0.50**

![Handwriting with variation 0.50](figures/variation_050.png)

**Variation: 1.00**

![Handwriting with variation 1.00](figures/variation_100.png)

*Identical input text and random seed (42), with different latent variation scales. Increasing the scale permits greater deviation from the character-specific latent mean but can also introduce shape distortions.*

Specific errors observed during the human transcription review include:

| Intended text | Recognized text | Observation |
|---|---|---|
| January 15 2028 | January 18 2028 | Digit confusion changes the meaning of the date. |
| Small ideas can make a difference | Small ideas can male a difference | A visually ambiguous character changes a word. |
| Bookkeeper and Mississippi | Bookkeeper and Mississipi | Repeated-character sequence is misread. |
| ABCDEFGHIJKLMNOPQRSTUVWXYZ | ABCDGCGHIJKLMNOPQRSTUVWXYZ | Several uppercase characters are not reliably distinguishable. |

The errors illustrate why successful trajectory generation cannot be treated as proof of textual fidelity. Numerical errors are especially consequential because context may not reveal the intended value. The low isolated-character accuracy also shows that the high text transcription accuracy should not be interpreted as uniformly high glyph quality.

Overall, the system produces useful demonstrations of controllable handwriting generation, with reliable technical completion but inconsistent character fidelity. Its outputs remain unsuitable for applications requiring exact transcription without human verification.

## 5. Ethical Considerations and Responsible Use

### 5.1 Misuse and authenticity

Generated handwriting could be used to misrepresent authorship or create misleading handwritten documents. The NIST Generative AI Profile identifies information integrity and misuse among the risks that generative AI systems should address (NIST, 2024). For this application, authenticity is especially relevant because handwritten content may be interpreted as evidence of a person's involvement or approval.

The application does not accept reference handwriting or provide writer-specific conditioning, signature imitation, or handwriting style transfer. Generation requires explicit user action, and PNG and SVG outputs include an AI-generated handwriting label. The application runs locally rather than exposing a public generation service. These decisions reduce some misuse opportunities but do not prevent a user from entering misleading text, removing labels, or repurposing outputs. Generated handwriting should not be presented as authentic human-written evidence.

### 5.2 Data rights and privacy

BRUSH contains handwriting contributed by human writers. The project uses the dataset for noncommercial academic research and credits its source.

Raw records, processed caches, and trained model artifacts are excluded from the version-controlled repository. The published dataset terms permit noncommercial research use but do not explicitly address redistribution of independently trained model weights. Public distribution of trained artifacts is therefore deferred pending clarification of the applicable permissions.

The absence of exact training trajectory matches does not eliminate privacy or memorization concerns. Further evaluation of approximate training-sample similarity would provide a more comprehensive assessment of memorization risk.

### 5.3 Representation and bias

The model's learned distribution reflects the writing styles and character frequencies represented in BRUSH. Class-balanced sampling addresses frequency imbalance but does not establish representative coverage across demographic groups, languages, accessibility needs, or writing conventions. Writer-disjoint validation reduces one form of evaluation leakage, but no demographic fairness assessment was performed.

The scope is explicitly limited to 62 English alphanumeric classes. The application should not be represented as supporting all languages or handwriting styles. The observed digit and character ambiguities also make the output inappropriate for medical, legal, financial, or other high-consequence records without independent verification.

## 6. Limitations and Future Improvements

The principal limitation is the difference between accurate reconstruction and readable generation. The selected checkpoint achieved a validation stroke-ending F1 score of 0.9771, yet isolated character recognition reached only 60.89%. The learned latent distribution and fixed-length decoder can produce ambiguous or malformed shapes even when trajectory geometry and stroke boundaries are structurally valid.

Independent character generation also limits consistency across a word or sentence. The composition engine imposes layout rules rather than learning contextual connections, writer-level style, or natural variation in spacing. Punctuation, multiline layout, connected cursive, and languages beyond the supported vocabulary are outside the current scope.

The human evaluation involved one reviewer and four samples per character class. Repeated text prompts, predictable sequences, normalized isolated character dimensions, and review image preparation may influence recognition. The reported figures are descriptive of the evaluation suite, not population-level estimates of handwriting readability. The final release was not evaluated for reconstruction on the reserved writer test partition, and exact-match testing does not measure approximate memorization.

Future work should prioritize character fidelity before expanding functionality. A stroke-aware decoder, a character recognition objective evaluated with an independent recognizer, and a richer conditional latent distribution could improve readability. Contextual generation or a shared style latent could improve consistency across characters. Evaluation should include multiple independent reviewers, more samples per class, a separate held-out writer assessment, and nearest-neighbor comparisons for approximate training-sample similarity.

The notebook executes end to end in the validated local development environment with the required data caches and frozen model artifacts available. Installation and regression testing were also performed in an isolated Python environment, with model inference verified on both CPU and Apple MPS.

Independent model reproduction requires obtaining the authorized dataset, installing the recorded dependencies, preparing the data, training the model, and estimating character-specific latent statistics. A separate training configuration supports reproduction without overwriting the recorded release.

Independent training does not guarantee identical checkpoint fingerprints or evaluation results across hardware and software environments. The complete retraining workflow has not been repeated following repository cleanup.

The project demonstrates a complete small-scale generative system: human handwriting data preparation, model implementation and training, latent sampling, rendering, interactive use, and evaluation. Its strongest results are structural completion and controlled generation. Its most important remaining improvement is reliable preservation of the intended character identity.

## References

Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. *International Conference on Learning Representations (ICLR).* https://arxiv.org/abs/1312.6114

Kotani, A., Tellex, S., & Tompkin, J. (2020). Generating handwriting via decoupled style descriptors. *European Conference on Computer Vision (ECCV).* https://arxiv.org/abs/2008.11354

National Institute of Standards and Technology (NIST). (2024). *Artificial intelligence risk management framework: Generative artificial intelligence profile* (NIST AI 600-1). https://doi.org/10.6028/NIST.AI.600-1
