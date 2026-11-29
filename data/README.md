# Dataset Documentation

## 1. Dataset Overview

The BRown University Stylus Handwriting (BRUSH) dataset provides human-written handwriting trajectories with corresponding text and character-level alignment annotations.

The dataset supports conditional handwriting generation by associating textual content with sequential pen movements.

## 2. Dataset Source

- Dataset: BRown University Stylus Handwriting (BRUSH)
- Publication: Generating Handwriting via Decoupled Style Descriptors
- Project website: [https://dsd.cs.brown.edu/](https://dsd.cs.brown.edu/)
- Official repository: [https://github.com/brownvc/decoupled-style-descriptors](https://github.com/brownvc/decoupled-style-descriptors)
- Dataset archive: `refined_BRUSH.zip`

## 3. Dataset Acquisition

1. Download `refined_BRUSH.zip` using the dataset download link provided in the official repository.
2. Place the downloaded archive at: `data/raw/refined_BRUSH.zip`

The archive is accessed directly during dataset preparation. Full archive extraction is not required.

## 4. Dataset Structure

The archive contains handwriting samples organized by writer and sample identifiers.

Each original handwriting record contains:

| Component | Description                                                                 |
| --------- | --------------------------------------------------------------------------- |
| Text      | Target character sequence                                                   |
| Drawing   | Numerical array containing spatial coordinates and stroke-ending indicators |
| Alignment | Numerical matrix associating pen points with target characters              |

The drawing array has dimensions `(number_of_points, 3)`.

The alignment array has dimensions `(number_of_points, number_of_characters)`.

Each original sample has corresponding Resample20 and Resample25 representations. These representations are derived from the same underlying handwriting sample and are not treated as independent observations.

Additional intermediate records are excluded from the initial implementation.

## 5. Feasibility Validation Results

### Numerical Validation

| Metric                                           | Result |
| ------------------------------------------------ | ------ |
| Original handwriting samples                     | 27,649 |
| Successfully decoded samples                     | 27,649 |
| Valid samples                                    | 27,639 |
| Excluded samples                                 | 10     |
| Validation success rate                          | 99.96% |
| Distinct writers                                 | 170    |
| Distinct characters                              | 86     |
| Distinct text prompts                            | 2,797  |
| Distinct valid trajectories                      | 27,639 |
| Exact duplicate trajectories among valid samples | 0      |

The ten excluded samples contain non-space characters without corresponding aligned pen points.

### Character Coverage

|Character category|Distinct characters|
|---|---|
|Lowercase English letters|26|
|Uppercase English letters|26|
|Numerical digits|10|
|Punctuation and whitespace|24|
|Total|86|

All uppercase and lowercase English letters are represented across all 170 writers.

### Original Sequence Length Distribution

|Statistic|Pen points|
|---|---|
|Minimum|41|
|Median|265|
|Mean|276.75|
|90th percentile|373|
|95th percentile|426|
|99th percentile|579|
|Maximum|1,403|

### Visual Validation

A reproducible sample of 30 original handwriting records from 30 distinct writers was reviewed for readability, text consistency, stroke continuity, geometry, and character alignment.

|Classification|Count|
|---|---|
|Acceptable|27|
|Borderline|3|
|Unsuitable|0|

The observed visual acceptance rate was 90%. The assessment was qualitative, used known target text, and does not establish corpus-wide transcription accuracy.

## 6. Training Representation

Resample20 is selected as the primary training representation based on numerical validation, preliminary visual assessment, complete character coverage, and reduced maximum trajectory length. Original trajectories remain the reference representation. Resample25 is retained as a potential controlled experimental alternative.

## 7. Dataset Partitioning

### 7.1 Partitioning Strategy

Writer-disjoint dataset partitioning prevents handwriting samples from the same writer from appearing across training, validation, and test partitions. Writer identifiers are allocated using a deterministic random generator with seed 42 and an allocation ratio of 80:10:10. All 27,635 eligible Resample20 records are retained.

### 7.2 Final Partition Allocation

| Metric                | Training | Validation | Testing |
| --------------------- | -------- | ---------- | ------- |
| Records               | 22,162   | 2,747      | 2,726   |
| Writers               | 136      | 17         | 17      |
| Distinct text prompts | 2,216    | 652        | 603     |
| Distinct characters   | 86       | 86         | 86      |

All primary partitions retain complete character coverage.

### 7.3 Test Subsets

Test records are classified according to target text exposure during model development.

| Subset               | Records | Writers | Distinct Texts | Distinct Characters |
| -------------------- | ------- | ------- | -------------- | ------------------- |
| Familiar text        | 2,464   | 17      | 344            | 86                  |
| Validation-only text | 6       | 4       | 6              | 36                  |
| Unseen text          | 256     | 17      | 253            | 85                  |

Familiar-text records contain target text present in the training partition.
Validation-only text records contain target text present in validation but absent from training.
Unseen-text records contain target text absent from both training and validation.
The naturally occurring unseen-text subset supports content generalization assessment without requiring additional training record exclusions.
The validation-only subset is retained for completeness but is insufficient for meaningful standalone statistical conclusions.

### 7.4 Leakage Prevention

Partition validation confirmed:

- No writer overlap.
- No record identifier overlap.
- No exact trajectory hash overlap.
- No unseen-text prompt exposure in training or validation.
- Complete record conservation.
- Mutually exclusive test subset assignments.

Exact text comparison does not establish semantic novelty. Exact trajectory hashing does not detect near-duplicate trajectories. Data-dependent preprocessing parameters must be calculated exclusively from the training partition.

### 7.5 Reproducibility

Generate dataset partitions from the validated eligibility manifest:

```
python scripts/partition_dataset.py
```

Record-level partition manifests are stored in `data/processed/partitions/`

Aggregate partition statistics, character coverage, configuration, and manifest fingerprints are stored in `reports/dataset_partitioning/`

Record-level manifests are excluded from version control.

All 21 partition generation acceptance checks and all 24 partitioning unit tests passed.

Repeated partition generation produced identical report fingerprints, confirming deterministic partition allocation and serialization.

## 8. Serialization and Security

The dataset contains Python pickle serialized records. Dataset preparation uses non-executing parsing of the expected numerical representation rather than unrestricted pickle deserialization. Unexpected serialization layouts and invalid numerical records are identified and excluded or investigated.

## 9. Usage Restrictions

The dataset is provided for noncommercial research under the usage terms published by the dataset authors. Applicable terms are available at: [https://github.com/brownvc/decoupled-style-descriptors#terms-of-use](https://github.com/brownvc/decoupled-style-descriptors#terms-of-use)

The project is intended for noncommercial academic research.

Raw data, processed data, and trained model checkpoints are excluded from public version control. Redistribution and public deployment remain subject to applicable permissions.

## 10. Dataset Limitations

- The dataset is limited to the English characters represented in the collected samples.
- Character frequencies are uneven.
- Many writers provide handwriting for identical text prompts.
- Writing quality and character formation vary across writers.
- Character alignment annotations may contain ambiguities.
- Exact duplicate screening does not establish the absence of near-duplicate trajectories.
- Dataset representation may not generalize to all handwriting styles.
- Public distribution rights for trained model weights require clarification.

## 11. References

Generating Handwriting via Decoupled Style Descriptors. European Conference on Computer Vision (ECCV), 2020.

Project website: [https://dsd.cs.brown.edu/](https://dsd.cs.brown.edu/)

Official implementation and dataset repository: [https://github.com/brownvc/decoupled-style-descriptors](https://github.com/brownvc/decoupled-style-descriptors)

## 12. Final Dataset Validation

The original and Resample20 handwriting representations were validated using the implemented dataset decoder and validator.

Original records were validated before their corresponding Resample20 representations were considered for inclusion. Invalid original records and derived representations were excluded without modification.

|Metric|Result|
|---|---|
|Original records|27,649|
|Valid original records|27,639|
|Invalid original records|10|
|Resample20 candidates|27,639|
|Valid Resample20 records|27,635|
|Invalid Resample20 records|4|
|Resample20 validation success rate|99.99%|
|Original dataset retention|99.95%|
|Eligible writers|170|
|Distinct characters|86|
|Distinct text prompts|2,795|
|Exact duplicate trajectories|0|

All excluded records contained non-whitespace characters without corresponding aligned pen points.

### Selected Training Representation

Resample20 is selected as the primary training representation based on numerical validity, preliminary visual quality assessment, character coverage, and reduced maximum trajectory length.

|Sequence length statistic|Pen points|
|---|---|
|Minimum|41|
|Median|265|
|Mean|276.12|
|90th percentile|392|
|95th percentile|434|
|99th percentile|527|
|Maximum|801|

### Reproduce Dataset Validation

Execute the following command from the project root:

```
python scripts/audit_dataset.py
```

Aggregate validation results are recorded in `reports/dataset_validation/`

Record-level eligibility and exclusion manifests are generated in `data/processed/validation/`

Record-level manifests are excluded from version control.

All automated dataset audit acceptance checks passed. The dataset decoder and validator also passed all 39 automated tests.

## 13. Trajectory Preprocessing

### 13.1 Coordinate Representation

Absolute handwriting coordinates are converted into relative pen displacements. The first pen point is translated to the coordinate origin. Subsequent points represent horizontal and vertical movement relative to the preceding point. Movement between strokes is retained to preserve the spatial relationships between individual strokes. The original coordinate origin is retained as reconstruction metadata and is not supplied to the generative model.

### 13.2 Normalization

A shared root mean square scaling factor is calculated from horizontal and vertical displacements in the training partition. The artificial initial zero displacement of each trajectory is excluded from normalization fitting.

|Parameter|Value|
|---|---|
|Normalization method|Shared root mean square|
|Shared scaling factor|32.35177095500801|
|Fitting partition|Training|
|Fitting records|22,162|
|Fitting pen movements|6,150,471|
|Normalized training RMS|0.99999999909874|

The same scaling factor is applied to both coordinate axes to preserve handwriting proportions. Validation and test trajectories use the training-derived scaling factor without modification.

### 13.3 Model-Ready Features

Each handwriting trajectory is represented as a Float32 array with shape `(number_of_points, 4)`.

| Column | Feature      | Description                          |
| ------ | ------------ | ------------------------------------ |
| 0      | delta_x      | Normalized horizontal displacement   |
| 1      | delta_y      | Normalized vertical displacement     |
| 2      | stroke_end   | Binary stroke termination indicator  |
| 3      | sequence_end | Binary sequence completion indicator |

The sequence completion indicator is active only at the final pen point. All original stroke termination indicators are preserved.

### 13.4 Reconstruction Validation

Preprocessed trajectories are reconstructed by reversing the normalization and accumulating relative displacements. Coordinate calculations and reconstruction use Float64 precision. Model-ready features use Float32 precision to reduce training memory requirements.

|Metric|Training|Validation|Testing|
|---|---|---|---|
|Records validated|22,162|2,747|2,726|
|Successful reconstructions|22,162|2,747|2,726|
|Maximum absolute coordinate error|0.00007863|0.00007615|0.00007741|
|Mean absolute coordinate error|0.00000710|0.00000710|0.00000741|
|Stroke preservation|100%|100%|100%|
|Valid sequence termination|100%|100%|100%|

All 27,635 eligible handwriting records satisfied the reconstruction tolerance of 0.001 dataset coordinate units. No eligible records were excluded during preprocessing. All 31 trajectory preprocessing unit tests and all 24 full-dataset preprocessing acceptance checks passed.

### 13.5 Reproducibility

Execute preprocessing validation from the project root:

```
python scripts/validate_preprocessing.py
```

Normalization parameters are stored in:

`configs/normalization.json`

Aggregate validation results are stored in:

`reports/trajectory_preprocessing/summary.json`

Partition fingerprints and individual trajectory fingerprints are verified before processing.

Normalization parameters remain fixed throughout model training, validation, testing, and inference.

## 14. Character Tokenization

### 14.1 Tokenization Strategy

Character-level tokenization is used to preserve individual characters, capitalization, punctuation, whitespace, and character ordering. The vocabulary is constructed exclusively from text in the training partition. Characters are sorted deterministically to ensure reproducible token assignments. Unsupported characters are explicitly rejected. Unknown-character substitution, automatic spelling correction, and Unicode normalization are not applied.

### 14.2 Vocabulary

|Character category|Count|
|---|---|
|Uppercase English letters|26|
|Lowercase English letters|26|
|Numerical digits|10|
|Punctuation and whitespace|24|
|Supported characters|86|
|Special tokens|3|
|Total vocabulary size|89|

### 14.3 Special Tokens

|Token|Identifier|Purpose|
|---|---|---|
|PAD|0|Sequence padding|
|BOS|1|Beginning of text sequence|
|EOS|2|End of text sequence|

Character token identifiers range from 3 to 88. Beginning and ending tokens are added during text encoding. Padding is introduced during batch construction.

### 14.4 Dataset-Wide Validation

|Metric|Training|Validation|Testing|
|---|---|---|---|
|Records processed|22,162|2,747|2,726|
|Successful encodings|22,162|2,747|2,726|
|Successful round trips|22,162|2,747|2,726|
|Round-trip accuracy|100%|100%|100%|
|Unsupported characters|0|0|0|
|Minimum token sequence length|5|7|11|
|Maximum token sequence length|26|25|25|

All 27,635 eligible records were successfully encoded and reconstructed without text modification. All 32 tokenizer unit tests and 28 dataset-wide tokenization acceptance checks passed.

### 14.5 Reproducibility

Execute tokenizer fitting and validation from the project root:

```
python scripts/validate_tokenizer.py
```

The vocabulary configuration is stored in:

`configs/tokenizer.json`

Aggregate validation results are stored in:

`reports/character_tokenization/summary.json`

Repeated execution produced identical configuration and report fingerprints. The persisted vocabulary can reconstruct the tokenizer without accessing or refitting the training dataset. The vocabulary and token identifiers remain fixed throughout model training, validation, testing, and inference.

### 14.6 Limitations

The tokenizer supports only characters represented in the training vocabulary. Additional Unicode characters, accented letters, emojis, and unsupported punctuation are outside the supported character set.

Successful tokenization establishes numerical text representation correctness but does not establish generated handwriting readability.

## 15. Model-Ready Dataset and Batch Construction

### 15.1 Processed Dataset Cache

Validated handwriting records are transformed using the frozen character tokenizer and trajectory normalization parameters. Variable-length text and trajectory sequences are concatenated into contiguous numerical arrays. Offset arrays identify individual sample boundaries. Each partition is stored as a NumPy NPZ archive containing:

|Array|Data type|Shape|
|---|---|---|
|text_tokens|Int64|(total_text_tokens,)|
|text_offsets|Int64|(number_of_records + 1,)|
|trajectory_features|Float32|(total_trajectory_points, 4)|
|trajectory_offsets|Int64|(number_of_records + 1,)|

Processed caches are loaded without allowing pickle deserialization.

### 15.2 Cache Preparation Results

|Metric|Training|Validation|Testing|
|---|---|---|---|
|Records|22,162|2,747|2,726|
|Text tokens|430,650|52,991|52,797|
|Trajectory points|6,172,633|719,836|738,087|
|Minimum trajectory length|41|57|69|
|Maximum trajectory length|801|645|650|
|Cache size (MiB)|97.81|11.43|11.71|

All 27,635 eligible records were retained. All 33 cache preparation acceptance checks passed.

### 15.3 PyTorch Dataset

The custom map-style PyTorch Dataset loads packed numerical arrays into memory and retrieves individual samples using sequence offsets. Each sample contains its partition index, text token identifiers, and normalized trajectory features. Returned tensors contain independent copies to prevent unintended modification of cached data. Dataset validation includes fingerprint verification, offset consistency, numerical validity, token identifier bounds, data types, and record counts.

### 15.4 Dynamic Batch Construction

Variable-length sequences are padded to the longest corresponding sequence within each batch.

|Tensor|Shape|Data type|
|---|---|---|
|sample_indices|(B,)|Int64|
|text_tokens|(B, S)|Int64|
|text_lengths|(B,)|Int64|
|text_padding_mask|(B, S)|Boolean|
|decoder_inputs|(B, T, 5)|Float32|
|trajectory_targets|(B, T, 4)|Float32|
|trajectory_lengths|(B,)|Int64|
|trajectory_padding_mask|(B, T)|Boolean|

B represents batch size, S represents the maximum text sequence length, and T represents the maximum trajectory sequence length within the batch. Boolean padding masks use True for padded positions and False for valid positions.

### 15.5 Teacher Forcing

Autoregressive decoder inputs are constructed by shifting ground-truth trajectory features by one position. A fifth feature identifies the beginning of the trajectory sequence. The initial decoder input is `[0.0, 0.0, 0.0, 0.0, 1.0]`. Subsequent decoder inputs contain the preceding ground-truth trajectory features with the sequence-start indicator set to zero. Prediction targets retain the original four-feature trajectory representation. The final target point is excluded from the shifted decoder input. Causal attention masking is implemented separately within the Transformer model.

### 15.6 Length-Aware Batch Sampling

Randomized bucket sampling groups trajectories with similar sequence lengths while maintaining reproducible, epoch-dependent sample ordering.

|Parameter|Initial value|
|---|---|
|Batch size|8|
|Bucket size multiplier|100|
|Bucket size|800|
|Random seed|42|
|Drop incomplete batches|False|

Every training record is included exactly once per epoch.

### 15.7 Batching Efficiency

Random and length-aware batching were compared using the complete training partition, batch size eight, random seed 42, and epoch zero.

|Metric|Random batching|Length-aware batching|
|---|---|---|
|Training records|22,162|22,162|
|Batches|2,771|2,771|
|Valid trajectory positions|6,172,633|6,172,633|
|Allocated positions|9,278,862|6,237,964|
|Padded positions|3,106,229|65,331|
|Padding percentage|33.48%|1.05%|
|Attention cost proxy|4,020,660,722|1,949,262,032|

Length-aware batching reduced padded positions by 97.90%, allocated positions by 32.77%, and estimated decoder self-attention computation by 51.52%. The attention cost proxy is calculated as the sum of batch size multiplied by squared padded trajectory length across all batches. It does not represent measured GPU runtime.

### 15.8 Validation Results

| Validation activity                      | Result         |
| ---------------------------------------- | -------------- |
| Cache preparation acceptance checks      | 33/33 passed   |
| Representative sample inspections        | 9/9 passed     |
| CPU batch integration checks             | 12/12 passed   |
| MPS tensor transfer checks               | 8/8 passed     |
| Length-aware batching integration checks | 11/11 passed   |
| Handwriting Dataset unit tests           | 28/28 passed   |
| Batch collation unit tests               | 25/25 passed   |
| Length-aware batch sampler unit tests    | 22/22 passed   |
| Complete regression suite                | 201/201 passed |

### 15.9 Reproducibility

Generate model-ready dataset caches from the project root:

```
python scripts/prepare_training_data.py
```

Processed dataset caches are stored in:

`data/processed/model_ready/`

Aggregate preparation results are stored in:

`reports/training_data_preparation/summary.json`

Record-level dataset caches are excluded from version control.

Actual Transformer training throughput, GPU memory consumption, and training stability remain subject to model-level validation.

## 16. End-to-End Data Pipeline Integration

### 16.1 Unified DataLoader Interface

The reusable DataLoader factory integrates validated dataset caches, frozen preprocessing configurations, length-aware batch sampling, and autoregressive batch collation. The factory verifies tokenizer, normalization, and dataset cache fingerprints before constructing a DataLoader. Training sample ordering changes deterministically between epochs. Validation and testing sample ordering remains fixed. No incomplete batches are discarded, ensuring complete partition coverage.

### 16.2 Pipeline Configuration

|Parameter|Initial value|
|---|---|
|Batch size|8|
|Bucket size multiplier|100|
|Random seed|42|
|DataLoader workers|0|
|Drop incomplete batches|False|

These parameters establish the initial data loading configuration and may be adjusted based on model training requirements.

### 16.3 Full-Epoch Validation Results

|Metric|Training|Validation|Testing|
|---|---|---|---|
|Records|22,162|2,747|2,726|
|Batches|2,771|344|341|
|Valid text tokens|430,650|52,991|52,797|
|Valid trajectory points|6,172,633|719,836|738,087|
|Text padding percentage|10.26%|10.60%|10.41%|
|Trajectory padding percentage|1.05%|1.06%|1.04%|
|Maximum trajectory length|801|645|650|
|Acceptance checks|9/9|9/9|9/9|

All 27,635 eligible records, 536,438 text tokens, and 7,630,556 trajectory points were successfully consumed across 3,456 batches. Full-epoch validation confirmed complete sample coverage, correct sequence lengths, numerical validity, padding consistency, teacher-forcing alignment, and reproducible partition-specific ordering. No records were omitted or duplicated.

### 16.4 Reproducibility

Execute complete data pipeline validation from the project root:

```
python scripts/validate_data_pipeline.py
```

Aggregate validation results are stored in:

`reports/data_pipeline/summary.json`

Repeated execution produced identical SHA-256 report fingerprints.

Execution time and throughput measurements are excluded from the persisted report because these measurements may vary across executions and hardware configurations.

### 16.5 Automated Testing

|Component|Passing tests|
|---|---|
|Dataset decoder|17|
|Dataset validator|22|
|Dataset partitioning|24|
|Trajectory preprocessing|31|
|Character tokenizer|32|
|Handwriting Dataset|28|
|Batch collation|25|
|Length-aware batch sampler|22|
|DataLoader factory|17|
|Total|218|

All automated regression tests passed. The data pipeline is validated for conditional autoregressive handwriting model development. Transformer training stability, computational requirements, convergence, and generated handwriting quality remain subject to model-level evaluation.