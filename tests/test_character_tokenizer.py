
"""Tests for deterministic character-level tokenization."""

import pytest

from handwriting_studio.character_tokenizer import CharacterTokenizer


@pytest.fixture
def tokenizer() -> CharacterTokenizer:
    """Provide a controlled character vocabulary."""
    return CharacterTokenizer.fit([
        "Hello AI!",
        "Hello 123!",
        "aA"
    ])


def test_vocabulary_construction(tokenizer: CharacterTokenizer) -> None:
    """Retain each distinct training character exactly once."""
    expected_characters = tuple(sorted(set("Hello AI!123a")))

    assert tokenizer.characters == expected_characters


def test_vocabulary_size(tokenizer: CharacterTokenizer) -> None:
    """Include all character tokens and three special tokens."""
    assert tokenizer.vocabulary_size == (
        len(tokenizer.characters) + 3
    )


def test_special_token_identifiers() -> None:
    """Reserve stable identifiers for special tokens."""
    assert CharacterTokenizer.PAD_TOKEN_ID == 0
    assert CharacterTokenizer.BOS_TOKEN_ID == 1
    assert CharacterTokenizer.EOS_TOKEN_ID == 2


def test_character_token_offset(tokenizer: CharacterTokenizer) -> None:
    """Ensure character tokens do not collide with special tokens."""
    assert min(tokenizer.character_to_token.values()) == 3


def test_token_mapping_is_bijective(tokenizer: CharacterTokenizer) -> None:
    """Ensure character mappings have unique inverse mappings."""
    for character, token_id in (
        tokenizer.character_to_token.items()
    ):
        assert (tokenizer.token_to_character[token_id] == character)


def test_deterministic_vocabulary() -> None:
    """Produce identical vocabularies from reordered training text."""
    first_tokenizer = CharacterTokenizer.fit(["Hello", "World"])

    second_tokenizer = CharacterTokenizer.fit(["World", "Hello"])

    assert first_tokenizer == second_tokenizer

    assert (
        first_tokenizer.character_to_token
        == second_tokenizer.character_to_token
    )


def test_encode_with_special_tokens(tokenizer: CharacterTokenizer) -> None:
    """Add beginning and ending tokens around encoded text."""
    token_ids = tokenizer.encode("Hello")

    assert token_ids[0] == tokenizer.BOS_TOKEN_ID
    assert token_ids[-1] == tokenizer.EOS_TOKEN_ID
    assert len(token_ids) == len("Hello") + 2


def test_encode_without_special_tokens(tokenizer: CharacterTokenizer) -> None:
    """Support character-only token sequences."""
    token_ids = tokenizer.encode(
        "Hello",
        add_special_tokens=False
    )

    assert len(token_ids) == len("Hello")

    assert all(
        token_id >= tokenizer.CHARACTER_TOKEN_OFFSET
        for token_id in token_ids
    )


@pytest.mark.parametrize(
    "text",
    [
        "Hello AI!",
        "Hello 123!",
        "aA",
        "aaa",
        "  Hello  ",
        "!",
        "123",
        " "
    ]
)
def test_text_round_trip(tokenizer: CharacterTokenizer, text: str) -> None:
    """Recover supported text without any character modification."""
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_case_sensitivity(tokenizer: CharacterTokenizer) -> None:
    """Assign distinct token identifiers to uppercase and lowercase."""
    assert (
        tokenizer.character_to_token["A"]
        != tokenizer.character_to_token["a"]
    )


def test_repeated_characters(tokenizer: CharacterTokenizer) -> None:
    """Preserve repeated characters within a sequence."""
    token_ids = tokenizer.encode("aaa", add_special_tokens=False)

    assert len(token_ids) == 3
    assert len(set(token_ids)) == 1


def test_decode_padded_sequence(tokenizer: CharacterTokenizer) -> None:
    """Remove padding and other special tokens during decoding."""
    token_ids = tokenizer.encode("Hello")

    token_ids.extend([tokenizer.PAD_TOKEN_ID, tokenizer.PAD_TOKEN_ID])

    assert tokenizer.decode(token_ids) == "Hello"


def test_unsupported_character_detection(tokenizer: CharacterTokenizer) -> None:
    """Identify distinct unsupported characters."""
    unsupported = tokenizer.unsupported_characters("Hello @@@?")

    assert unsupported == ("?", "@")


def test_reject_unsupported_text(tokenizer: CharacterTokenizer) -> None:
    """Reject text containing characters outside the vocabulary."""
    with pytest.raises(ValueError, match="Unsupported characters"):
        tokenizer.encode("Hello @")


def test_reject_empty_text(tokenizer: CharacterTokenizer) -> None:
    """Reject empty text sequences."""
    with pytest.raises(ValueError, match="must not be empty"):
        tokenizer.encode("")


def test_reject_nonstring_text(tokenizer: CharacterTokenizer) -> None:
    """Reject unsupported input data types."""
    with pytest.raises(TypeError, match="must be a string"):
        tokenizer.encode(123)


def test_reject_empty_vocabulary() -> None:
    """Reject fitting without supported training characters."""
    with pytest.raises(ValueError, match="must not be empty",):
        CharacterTokenizer.fit([])


def test_reject_duplicate_characters() -> None:
    """Reject vocabulary definitions containing duplicates."""
    with pytest.raises(ValueError, match="duplicate characters"):
        CharacterTokenizer(characters=("a", "a"))


def test_reject_unsorted_vocabulary() -> None:
    """Reject nondeterministically ordered vocabulary definitions."""
    with pytest.raises(ValueError, match="must be sorted"):
        CharacterTokenizer(characters=("b", "a"))


def test_reject_multicharacter_entries() -> None:
    """Require each vocabulary entry to be an individual character."""
    with pytest.raises(
        ValueError,
        match="individual characters",
    ):
        CharacterTokenizer(
            characters=("ab",)
        )


@pytest.mark.parametrize("invalid_token_id", [-1, 999, 2.5, True])
def test_reject_invalid_token_identifiers(
    tokenizer: CharacterTokenizer,
    invalid_token_id: int | float | bool
) -> None:
    """Reject unknown or incorrectly typed token identifiers."""
    with pytest.raises(ValueError):
        tokenizer.decode([invalid_token_id])


def test_fit_reject_nonstring_training_text() -> None:
    """Reject incorrectly typed vocabulary fitting inputs."""
    with pytest.raises(
        TypeError,
        match="must be a string"
    ):
        CharacterTokenizer.fit(["Hello", 123])
