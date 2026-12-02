"""File integrity verification using SHA-256."""

import hashlib
from pathlib import Path


def calculate_file_fingerprint(
    file_path: Path,
) -> str:
    """Calculate a file's SHA-256 fingerprint incrementally."""
    fingerprint = hashlib.sha256()

    with file_path.open("rb") as input_file:
        for block in iter(
            lambda: input_file.read(1024 * 1024),
            b"",
        ):
            fingerprint.update(block)

    return fingerprint.hexdigest()
