"""Score completed handwriting reviews against the frozen answer key."""

import argparse
import hashlib
import json
import string
from collections import Counter
from collections.abc import Sequence
from pathlib import Path


def edit_distance(reference: Sequence[str], response: Sequence[str]) -> int:
    """Calculate Levenshtein distance with unit edit costs."""
    previous = list(range(len(response) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, observed in enumerate(response, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[-1] + 1,
                    previous[j - 1] + int(expected != observed),
                )
            )
        previous = current
    return previous[-1]


def read_pairs(
    key: dict, responses: dict, group: str, count: int
) -> list[tuple[str, str]]:
    """Validate review coverage and join responses by unique sample ID."""
    expected = {r["review_id"]: r["expected_text"] for r in key[group]}
    observed = {r["review_id"]: r["recognized_text"] for r in responses[group]}
    if (
        len(key[group]) != count
        or len(responses[group]) != count
        or len(expected) != count
        or len(observed) != count
        or expected.keys() != observed.keys()
    ):
        raise ValueError(f"Invalid or mismatched review IDs: {group}")
    if any(not isinstance(v, str) for v in observed.values()):
        raise ValueError(f"Incomplete review: {group}")
    return [(value, observed[sample_id]) for sample_id, value in expected.items()]


def recognition_metrics(pairs: list[tuple[str, str]]) -> dict:
    """Calculate recognition counts and accuracies."""
    total = len(pairs)
    exact = sum(a == b for a, b in pairs)
    folded = sum(a.casefold() == b.casefold() for a, b in pairs)
    return {
        "samples": total,
        "exact_matches": exact,
        "case_insensitive_matches": folded,
        "case_sensitive_accuracy": exact / total,
        "case_insensitive_accuracy": folded / total,
        "unreadable": sum(b == "" for _, b in pairs),
    }


def transcription_metrics(pairs: list[tuple[str, str]], ignore_case: bool) -> dict:
    """Calculate corpus-level character and whitespace-token error rates."""
    if ignore_case:
        pairs = [(a.casefold(), b.casefold()) for a, b in pairs]
    chars = sum(len(a) for a, _ in pairs)
    words = sum(len(a.split()) for a, _ in pairs)
    char_edits = sum(edit_distance(a, b) for a, b in pairs)
    word_edits = sum(edit_distance(a.split(), b.split()) for a, b in pairs)
    exact = sum(a == b for a, b in pairs)
    return {
        "samples": len(pairs),
        "reference_characters_including_spaces": chars,
        "reference_whitespace_tokens": words,
        "character_edits": char_edits,
        "word_edits": word_edits,
        "character_error_rate": char_edits / chars,
        "word_error_rate": word_edits / words,
        "exact_matches": exact,
        "exact_match_rate": exact / len(pairs),
        "unreadable": sum(b == "" for _, b in pairs),
    }


def main() -> None:
    """Validate completed responses and write reproducible review metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-directory", type=Path, default=Path("outputs/final_evaluation")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/final_evaluation/human_review_summary.json"),
    )
    args = parser.parse_args()
    key_bytes = (args.input_directory / "review_answer_key.json").read_bytes()
    response_bytes = (args.input_directory / "review_responses.json").read_bytes()
    key, responses = json.loads(key_bytes), json.loads(response_bytes)
    characters = read_pairs(key, responses, "characters", 248)
    text = read_pairs(key, responses, "text", 60)
    vocabulary = string.ascii_uppercase + string.ascii_lowercase + string.digits
    if Counter(a for a, _ in characters) != Counter({c: 4 for c in vocabulary}):
        raise ValueError("Unexpected character class coverage")
    if any(len(b) > 1 for _, b in characters):
        raise ValueError("Invalid character response length")
    if len(Counter(a for a, _ in text)) != 20 or any(
        n != 3 for n in Counter(a for a, _ in text).values()
    ):
        raise ValueError("Unexpected text prompt coverage")
    overall = recognition_metrics(characters)
    summary = {
        "human_review_status": "complete",
        "answer_key_sha256": hashlib.sha256(key_bytes).hexdigest(),
        "responses_sha256": hashlib.sha256(response_bytes).hexdigest(),
        "character_evaluation": {
            **overall,
            "case_sensitive_target": 0.90,
            "target_met": overall["case_sensitive_accuracy"] >= 0.90,
            "by_category": {
                name: recognition_metrics(
                    [(a, b) for a, b in characters if a in subset]
                )
                for name, subset in [
                    ("uppercase", string.ascii_uppercase),
                    ("lowercase", string.ascii_lowercase),
                    ("digits", string.digits),
                ]
            },
            "by_class": {
                c: recognition_metrics([(a, b) for a, b in characters if a == c])
                for c in vocabulary
            },
            "confusions": [
                {"expected": a, "recognized": b, "count": n}
                for (a, b), n in Counter(
                    (a, b) for a, b in characters if a != b
                ).most_common()
            ],
        },
        "text_evaluation": {
            "case_sensitive": transcription_metrics(text, False),
            "case_insensitive": transcription_metrics(text, True),
        },
        "limitations": [
            "Single review response set; reviewer independence not verified.",
            ("Isolated normalized characters lack relative case and baseline context."),
            ("Contact-sheet cropping was not independently audited for every sample."),
            (
                "Repeated prompts and predictable alphabet "
                "sequences may aid transcription."
            ),
            (
                "Whitespace-token error rate includes alphabet "
                "and digit sequences as tokens."
            ),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Character accuracy:", f"{overall['case_sensitive_accuracy']:.2%}")
    print(
        "Text CER:",
        f"{summary['text_evaluation']['case_sensitive']['character_error_rate']:.2%}",
    )
    print(
        "Text WER:",
        f"{summary['text_evaluation']['case_sensitive']['word_error_rate']:.2%}",
    )
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
