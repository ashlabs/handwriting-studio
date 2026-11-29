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

Resample20 is the provisional primary training representation based on preliminary visual assessment. Final selection is subject to numerical validation and training performance. Original trajectories remain the reference representation. Resample25 is retained as a potential controlled experimental alternative.

## 7. Dataset Partitioning

Dataset partitions must satisfy the following requirements:

- Training, validation, and test writers are mutually exclusive.
- Original and derived representations of the same handwriting record remain within the same partition.
- Dataset partition assignments are reproducible.
- Data-dependent normalization parameters are calculated using training data only.
- Character coverage is evaluated independently for each partition.
- Additional evaluation prompts are reserved to assess unseen text generation.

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