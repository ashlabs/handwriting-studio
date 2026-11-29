
"""Character-level tokenization for conditional handwriting generation.

The vocabulary is constructed exclusively from training text.
Character identities, capitalization, punctuation, and whitespace
are preserved without automatic normalization.

Unsupported characters are rejected rather than replaced with
unknown-character tokens.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar, Mapping


@dataclass(frozen=True)
class CharacterTokenizer:
    """Deterministic character-level tokenizer.

    Attributes:
        characters: Sorted tuple of unique supported characters.

    Special token identifiers:
        0: Padding.
        1: Beginning of sequence.
        2: End of sequence.
    """

    PAD_TOKEN_ID: ClassVar[int] = 0
    BOS_TOKEN_ID: ClassVar[int] = 1
    EOS_TOKEN_ID: ClassVar[int] = 2

    CHARACTER_TOKEN_OFFSET: ClassVar[int] = 3

    characters: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate vocabulary structure and ordering."""
        if not self.characters:
            raise ValueError(
                "Character vocabulary must not be empty"
            )

        if any(
            not isinstance(character, str)
            or len(character) != 1
            for character in self.characters
        ):
            raise ValueError(
                "Vocabulary entries must be individual characters"
            )

        if len(set(self.characters)) != len(
            self.characters
        ):
            raise ValueError(
                "Vocabulary contains duplicate characters"
            )

        if self.characters != tuple(
            sorted(self.characters)
        ):
            raise ValueError(
                "Vocabulary characters must be sorted"
            )

    @classmethod
    def fit(
        cls,
        training_texts: Iterable[str]
    ) -> "CharacterTokenizer":
        """Construct a deterministic vocabulary from training text.

        Args:
            training_texts: Text prompts from the training partition.

        Returns:
            Tokenizer containing all distinct training characters.
        """
        character_set: set[str] = set()

        for text in training_texts:
            if not isinstance(text, str):
                raise TypeError(
                    "Training text must be a string"
                )

            character_set.update(text)

        return cls(
            characters=tuple(sorted(character_set))
        )

    @property
    def vocabulary_size(self) -> int:
        """Return the number of character and special tokens."""
        return (
            len(self.characters)
            + self.CHARACTER_TOKEN_OFFSET
        )

    @property
    def character_to_token(self) -> Mapping[str, int]:
        """Return the deterministic character-to-token mapping."""
        return MappingProxyType({
            character: (
                index + self.CHARACTER_TOKEN_OFFSET
            )
            for index, character in enumerate(
                self.characters
            )
        })

    @property
    def token_to_character(self) -> Mapping[int, str]:
        """Return the inverse mapping for character tokens."""
        return MappingProxyType({
            token_id: character
            for character, token_id
            in self.character_to_token.items()
        })

    def unsupported_characters(
        self,
        text: str
    ) -> tuple[str, ...]:
        """Identify distinct characters absent from the vocabulary."""
        return tuple(sorted(
            set(text) - set(self.characters)
        ))

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True
    ) -> list[int]:
        """Encode text into character token identifiers.

        Args:
            text: Text containing supported characters.
            add_special_tokens: Add beginning and ending tokens.

        Returns:
            List of integer token identifiers.

        Raises:
            TypeError: If the supplied text is not a string.
            ValueError: If text is empty or contains unsupported
                characters.
        """
        if not isinstance(text, str):
            raise TypeError(
                "Input text must be a string"
            )

        if not text:
            raise ValueError(
                "Input text must not be empty"
            )

        unsupported = self.unsupported_characters(text)

        if unsupported:
            unsupported_description = ", ".join(
                repr(character)
                for character in unsupported
            )

            raise ValueError(
                "Unsupported characters: "
                + unsupported_description
            )

        character_mapping = self.character_to_token

        token_ids = [
            character_mapping[character]
            for character in text
        ]

        if add_special_tokens:
            token_ids = [
                self.BOS_TOKEN_ID,
                *token_ids,
                self.EOS_TOKEN_ID
            ]

        return token_ids

    def decode(
        self,
        token_ids: Sequence[int]
    ) -> str:
        """Reconstruct text from character token identifiers.

        Beginning, ending, and padding tokens are omitted from
        the decoded text.

        Args:
            token_ids: Sequence of valid integer token identifiers.

        Returns:
            Reconstructed character sequence.

        Raises:
            ValueError: If a token identifier is invalid.
        """
        character_mapping = self.token_to_character

        special_token_ids = {
            self.PAD_TOKEN_ID,
            self.BOS_TOKEN_ID,
            self.EOS_TOKEN_ID
        }

        decoded_characters: list[str] = []

        for token_id in token_ids:
            if (
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
            ):
                raise ValueError(
                    "Token identifiers must be integers"
                )

            if token_id in special_token_ids:
                continue

            if token_id not in character_mapping:
                raise ValueError(
                    f"Invalid token identifier: {token_id}"
                )

            decoded_characters.append(
                character_mapping[token_id]
            )

        return "".join(decoded_characters)
