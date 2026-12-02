# Dataset

## Source

AI Handwriting Studio uses the BRown University Stylus Handwriting (BRUSH) dataset, introduced in _Generating Handwriting via Decoupled Style Descriptors_ (ECCV 2020).

- [Project website](https://dsd.cs.brown.edu/)
- [Official repository and dataset](https://github.com/brownvc/decoupled-style-descriptors)
- Archive: `refined_BRUSH.zip`

The dataset contains human-written pen trajectories, corresponding text, stroke-ending indicators, and character-level alignment annotations.

## Download and Preparation

Download `refined_BRUSH.zip` using the dataset link in the official repository and place it in:

`data/raw/refined_BRUSH.zip`

The preparation scripts read records directly from the archive. Manual extraction is not required.

Verify the archive from the project root:

```
shasum -a 256 -c reports/dataset_feasibility/dataset_sha256.txt
```

With the project environment installed and activated, execute:

```
python scripts/audit_dataset.py
python scripts/partition_dataset.py
python scripts/prepare_character_trajectories.py
```

These scripts validate handwriting records, create writer-disjoint partitions, and extract fixed-length character trajectories for model training.

Dataset records use Python pickle serialization. The dataset decoder parses the expected numerical representation without executing arbitrary pickle reconstruction instructions.

## Dataset Partitions

The validated dataset contains 27,635 handwriting records from 170 writers.

|Partition|Records|Writers|Character samples|
|---|---|---|---|
|Training|22,162|136|312,351|
|Validation|2,747|17|38,431|
|Testing|2,726|17|Not used|
|Total|27,635|170|350,782|

Partitions are writer-disjoint. The reserved testing partition was not used for CVAE training or checkpoint selection.

## Character Representation

Character trajectories are extracted using the dataset's alignment annotations. Stroke-wise arc-length resampling produces 48 points per character, with centered and uniformly scaled coordinates.

Each trajectory has shape `(48, 3)`:

|Feature|Description|
|---|---|
|x|Normalized horizontal coordinate|
|y|Normalized vertical coordinate|
|stroke_end|Binary stroke-ending indicator|

The model supports 62 character classes: uppercase letters, lowercase letters, and digits. Spaces are handled during text composition.

Processed datasets are stored in:

- `data/processed/character_local/training.npz`
- `data/processed/character_local/validation.npz`

Each archive contains character trajectories, character labels, and writer identifiers.

## Validation Reports

Dataset preparation statistics and fingerprints are retained in:

- `reports/dataset_validation/`
- `reports/dataset_partitioning/`
- `reports/character_local_data/`

Additional dataset analysis and preprocessing examples are provided in `generative_model.ipynb`.

## Usage Restrictions

BRUSH is provided for noncommercial research under the [dataset authors' terms of use](https://github.com/brownvc/decoupled-style-descriptors#terms-of-use).

Raw datasets, processed datasets, and trained model weights are excluded from version control. Redistribution and commercial use are subject to applicable permissions.

## Reference

Kotani, A., Tellex, S., & Tompkin, J. (2020). Generating handwriting via decoupled style descriptors. European Conference on Computer Vision (ECCV).