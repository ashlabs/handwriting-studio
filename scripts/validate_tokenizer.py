
"""Fit and validate the character tokenizer.

The tokenizer vocabulary is derived exclusively from the training
partition. The same vocabulary is used to validate text encoding
and decoding across all primary dataset partitions.

Aggregate validation results and vocabulary configuration are
persisted without publishing record-level dataset text.
"""

import hashlib
import json
from pathlib import Path

from handwriting_studio.character_tokenizer import (
    CharacterTokenizer,
)
from handwriting_studio.dataset_partitioning import (
    RecordMetadata,
)


PARTITION_DIRECTORY = Path(
    "data/processed/partitions"
)

PARTITION_REPORT_PATH = Path(
    "reports/dataset_partitioning/summary.json"
)

TOKENIZER_PATH = Path(
    "configs/tokenizer.json"
)

REPORT_DIRECTORY = Path(
    "reports/character_tokenization"
)

EXPECTED_CHARACTER_COUNT = 86
EXPECTED_VOCABULARY_SIZE = 89

EXPECTED_PARTITION_COUNTS = {
    "training": 22162,
    "validation": 2747,
    "testing": 2726,
}


def save_json(
    output_path: Path,
    content: object,
) -> None:
    """Write JSON content using deterministic serialization."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    serialized_content = json.dumps(
        content,
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"

    output_path.write_bytes(
        serialized_content.encode("utf-8")
    )


def calculate_file_fingerprint(
    file_path: Path,
) -> str:
    """Calculate the SHA-256 fingerprint of a file."""
    return hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()


def load_partition(
    partition_name: str,
    expected_fingerprint: str,
) -> list[RecordMetadata]:
    """Load records after verifying the frozen manifest.

    Raises:
        ValueError: If the fingerprint or record count differs
            from the established partition configuration.
    """
    partition_path = (
        PARTITION_DIRECTORY
        / f"{partition_name}.json"
    )

    actual_fingerprint = calculate_file_fingerprint(
        partition_path
    )

    if actual_fingerprint != expected_fingerprint:
        raise ValueError(
            f"Partition fingerprint mismatch: {partition_name}"
        )

    with partition_path.open(
        encoding="utf-8"
    ) as partition_file:
        records = json.load(partition_file)

    if len(records) != EXPECTED_PARTITION_COUNTS[
        partition_name
    ]:
        raise ValueError(
            f"Unexpected record count: {partition_name}"
        )

    return records


def validate_partition_tokenization(
    tokenizer: CharacterTokenizer,
    records: list[RecordMetadata],
) -> dict:
    """Validate lossless tokenization across a dataset partition.

    Args:
        tokenizer: Tokenizer fitted using training text only.
        records: Records belonging to the partition.

    Returns:
        Aggregate tokenization statistics.
    """
    successful_encodings = 0
    successful_round_trips = 0
    valid_token_sequences = 0
    valid_sequence_boundaries = 0
    valid_sequence_lengths = 0

    unsupported_characters: set[str] = set()

    text_lengths: list[int] = []
    token_sequence_lengths: list[int] = []

    for record in records:
        text = record["text"]

        text_lengths.append(len(text))

        unsupported = tokenizer.unsupported_characters(
            text
        )

        if unsupported:
            unsupported_characters.update(
                unsupported
            )
            continue

        token_ids = tokenizer.encode(text)

        successful_encodings += 1

        token_sequence_lengths.append(
            len(token_ids)
        )

        if tokenizer.decode(token_ids) == text:
            successful_round_trips += 1

        if all(
            tokenizer.CHARACTER_TOKEN_OFFSET
            <= token_id
            < tokenizer.vocabulary_size
            for token_id in token_ids[1:-1]
        ):
            valid_token_sequences += 1

        if (
            token_ids[0] == tokenizer.BOS_TOKEN_ID
            and token_ids[-1] == tokenizer.EOS_TOKEN_ID
        ):
            valid_sequence_boundaries += 1

        if len(token_ids) == len(text) + 2:
            valid_sequence_lengths += 1

    return {
        "records": len(records),
        "successful_encodings":
            successful_encodings,
        "successful_round_trips":
            successful_round_trips,
        "valid_token_sequences":
            valid_token_sequences,
        "valid_sequence_boundaries":
            valid_sequence_boundaries,
        "valid_sequence_lengths":
            valid_sequence_lengths,
        "unsupported_characters":
            sorted(unsupported_characters),
        "round_trip_accuracy": (
            successful_round_trips / len(records)
        ),
        "minimum_text_length":
            min(text_lengths),
        "maximum_text_length":
            max(text_lengths),
        "minimum_token_sequence_length":
            min(token_sequence_lengths, default=0),
        "maximum_token_sequence_length":
            max(token_sequence_lengths, default=0),
    }


def main() -> None:
    """Fit, validate, and persist the character tokenizer."""
    with PARTITION_REPORT_PATH.open(
        encoding="utf-8"
    ) as report_file:
        partition_report = json.load(report_file)

    partition_fingerprints = partition_report[
        "partition_manifest_sha256"
    ]

    training_records = load_partition(
        "training",
        partition_fingerprints["training"],
    )

    print("=== FIT CHARACTER TOKENIZER ===")
    print("Training records:", len(training_records))

    tokenizer = CharacterTokenizer.fit(
        record["text"]
        for record in training_records
    )

    print(
        "Supported characters:",
        len(tokenizer.characters),
    )

    print(
        "Vocabulary size:",
        tokenizer.vocabulary_size,
    )

    # Verify that training record ordering does not affect
    # vocabulary construction or token assignments.
    repeated_tokenizer = CharacterTokenizer.fit(
        record["text"]
        for record in reversed(training_records)
    )

    partition_results = {}

    print("\n=== VALIDATE PARTITIONS ===")

    for partition_name in EXPECTED_PARTITION_COUNTS:
        records = load_partition(
            partition_name,
            partition_fingerprints[partition_name],
        )

        partition_results[partition_name] = (
            validate_partition_tokenization(
                tokenizer,
                records,
            )
        )

        print(
            f"{partition_name}: "
            f"{len(records):,} records processed"
        )

    acceptance_checks = {
        "character_count_matches": (
            len(tokenizer.characters)
            == EXPECTED_CHARACTER_COUNT
        ),
        "vocabulary_size_matches": (
            tokenizer.vocabulary_size
            == EXPECTED_VOCABULARY_SIZE
        ),
        "deterministic_vocabulary": (
            tokenizer == repeated_tokenizer
        ),
        "special_token_identifiers_match": (
            tokenizer.PAD_TOKEN_ID == 0
            and tokenizer.BOS_TOKEN_ID == 1
            and tokenizer.EOS_TOKEN_ID == 2
        ),
        "character_token_identifiers_are_contiguous": (
            set(tokenizer.character_to_token.values())
            == set(range(
                tokenizer.CHARACTER_TOKEN_OFFSET,
                tokenizer.vocabulary_size,
            ))
        ),
        "all_eligible_records_processed": (
            sum(
                result["records"]
                for result in partition_results.values()
            ) == 27635
        ),
    }

    validation_fields = (
        "successful_encodings",
        "successful_round_trips",
        "valid_token_sequences",
        "valid_sequence_boundaries",
        "valid_sequence_lengths",
    )

    for partition_name, result in (
        partition_results.items()
    ):
        acceptance_checks[
            f"{partition_name}_record_count_matches"
        ] = (
            result["records"]
            == EXPECTED_PARTITION_COUNTS[partition_name]
        )

        for field_name in validation_fields:
            acceptance_checks[
                f"{partition_name}_{field_name}"
            ] = (
                result[field_name] == result["records"]
            )

        acceptance_checks[
            f"{partition_name}_no_unsupported_characters"
        ] = not result["unsupported_characters"]

    tokenizer_configuration = {
        "tokenizer_type": "character",
        "fitted_partition": "training",
        "fitted_record_count": len(training_records),
        "training_manifest_sha256":
            partition_fingerprints["training"],
        "number_of_characters":
            len(tokenizer.characters),
        "vocabulary_size":
            tokenizer.vocabulary_size,
        "special_tokens": {
            "PAD": tokenizer.PAD_TOKEN_ID,
            "BOS": tokenizer.BOS_TOKEN_ID,
            "EOS": tokenizer.EOS_TOKEN_ID,
        },
        "characters": list(tokenizer.characters),
        "character_to_token": dict(
            tokenizer.character_to_token
        ),
        "unsupported_character_policy": "reject",
        "unicode_normalization": "none",
    }

    summary = {
        "tokenizer_type": "character",
        "number_of_characters":
            len(tokenizer.characters),
        "vocabulary_size":
            tokenizer.vocabulary_size,
        "fitted_partition": "training",
        "fitted_record_count": len(training_records),
        "partitions": partition_results,
        "acceptance_checks": acceptance_checks,
    }

    print("\n=== TOKENIZER VALIDATION SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\n=== ACCEPTANCE CHECKS ===")

    for check_name, passed in (
        acceptance_checks.items()
    ):
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {check_name}")

    if not all(acceptance_checks.values()):
        raise SystemExit(
            "Tokenizer validation failed"
        )

    save_json(
        TOKENIZER_PATH,
        tokenizer_configuration,
    )

    # Verify that the persisted vocabulary can reconstruct
    # the original tokenizer without fitting it again.
    with TOKENIZER_PATH.open(
        encoding="utf-8"
    ) as configuration_file:
        saved_configuration = json.load(
            configuration_file
        )

    restored_tokenizer = CharacterTokenizer(
        characters=tuple(
            saved_configuration["characters"]
        )
    )

    configuration_matches = (
        restored_tokenizer == tokenizer
        and dict(restored_tokenizer.character_to_token)
        == saved_configuration["character_to_token"]
    )

    acceptance_checks[
        "persisted_tokenizer_configuration_matches"
    ] = configuration_matches

    if not configuration_matches:
        raise SystemExit(
            "Persisted tokenizer verification failed"
        )

    print(
        "PASS: persisted_tokenizer_configuration_matches"
    )

    summary["tokenizer_configuration_sha256"] = (
        calculate_file_fingerprint(TOKENIZER_PATH)
    )

    save_json(
        REPORT_DIRECTORY / "summary.json",
        summary,
    )

    print("\n=== SUPPORTED CHARACTERS ===")

    for character, token_id in (
        tokenizer.character_to_token.items()
    ):
        print(
            f"{token_id:>3}: {character!r}"
        )

    print(
        "\nTokenizer configuration:",
        TOKENIZER_PATH,
    )

    print(
        "Aggregate reports:",
        REPORT_DIRECTORY,
    )

    print(
        "Acceptance checks passed:",
        sum(acceptance_checks.values()),
        "/",
        len(acceptance_checks),
    )


if __name__ == "__main__":
    main()
