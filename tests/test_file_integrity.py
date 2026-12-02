"""Tests for file fingerprint calculation."""

import hashlib
from pathlib import Path

import pytest

from handwriting_studio.file_integrity import (
    calculate_file_fingerprint,
)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"handwriting studio",
        b"a" * (1024 * 1024 + 100),
    ],
)
def test_file_fingerprint(
    tmp_path: Path,
    content: bytes,
) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_file_fingerprint(path) == expected


def test_modified_file_fingerprint(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.bin"

    path.write_bytes(b"original")
    original = calculate_file_fingerprint(path)

    path.write_bytes(b"modified")
    modified = calculate_file_fingerprint(path)

    assert original != modified


def test_missing_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        calculate_file_fingerprint(
            tmp_path / "missing.bin"
        )