
"""Tests for non-executing BRUSH handwriting record decoding."""

import pickletools
import zipfile
from pathlib import Path

import numpy as np
import pytest

from handwriting_studio.dataset_decoder import (
    DatasetDecodingError,
    HandwritingRecord,
    construct_array,
    decode_handwriting_record,
    extract_array_shapes,
    parse_serialization
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ARCHIVE = (
    PROJECT_ROOT / "data" / "raw" / "refined_BRUSH.zip"
)


@pytest.fixture(scope="module")
def dataset_archive():
    """Provide access to the locally validated BRUSH archive."""
    if not DATASET_ARCHIVE.is_file():
        pytest.fail(
            f"Required dataset archive not found: {DATASET_ARCHIVE}"
        )

    with zipfile.ZipFile(DATASET_ARCHIVE) as archive:
        yield archive


@pytest.fixture
def original_payload(dataset_archive) -> bytes:
    """Return the reference original handwriting record."""
    return dataset_archive.read("BRUSH/0/0")


@pytest.mark.parametrize(
    ("sample_name", "expected_number_of_points"),
    [
        ("BRUSH/0/0", 689),
        ("BRUSH/0/0_resample20", 449),
        ("BRUSH/0/0_resample25", 360),
    ],
)
def test_decode_supported_representations(
    dataset_archive,
    sample_name: str,
    expected_number_of_points: int,
) -> None:
    """Verify decoding of original and resampled representations."""
    record = decode_handwriting_record(
        dataset_archive.read(sample_name)
    )

    assert isinstance(record, HandwritingRecord)
    assert record.text == "qualms politics ;[A"

    assert record.drawing.shape == (
        expected_number_of_points,
        3,
    )

    assert record.alignment.shape == (
        expected_number_of_points,
        19,
    )

    assert record.drawing.dtype == np.dtype("<f8")
    assert record.alignment.dtype == np.dtype("<f8")

    assert record.drawing.flags.c_contiguous
    assert record.alignment.flags.c_contiguous

    assert not record.drawing.flags.writeable
    assert not record.alignment.flags.writeable


def test_extract_declared_array_shapes(
    original_payload: bytes,
) -> None:
    """Verify explicit shape extraction from serialized metadata."""
    instructions = parse_serialization(original_payload)

    assert extract_array_shapes(instructions) == [
        (689, 3),
        (689, 19),
    ]


def test_construct_array() -> None:
    """Verify numerical reconstruction from a controlled byte buffer."""
    expected_array = np.array(
        [
            [1.0, 2.0, 0.0],
            [3.0, 4.0, 1.0],
        ],
        dtype="<f8",
    )

    reconstructed_array = construct_array(
        expected_array.tobytes(),
        (2, 3),
    )

    np.testing.assert_array_equal(
        reconstructed_array,
        expected_array,
    )


def test_reject_incorrect_buffer_size() -> None:
    """Reject numerical buffers inconsistent with declared dimensions."""
    numerical_buffer = np.zeros(
        (2, 3),
        dtype="<f8",
    ).tobytes()

    with pytest.raises(
        DatasetDecodingError,
        match="Numerical buffer size",
    ):
        construct_array(numerical_buffer, (3, 3))


def test_reject_empty_payload() -> None:
    """Reject empty serialized records."""
    with pytest.raises(DatasetDecodingError):
        decode_handwriting_record(b"")


def test_reject_invalid_payload() -> None:
    """Reject content that is not a supported serialized record."""
    with pytest.raises(DatasetDecodingError):
        decode_handwriting_record(b"invalid record")


def test_reject_truncated_payload(
    original_payload: bytes,
) -> None:
    """Reject incomplete serialized records."""
    with pytest.raises(DatasetDecodingError):
        decode_handwriting_record(original_payload[:-10])


def test_reject_trailing_bytes(
    original_payload: bytes,
) -> None:
    """Reject unexpected content after the record terminator."""
    with pytest.raises(
        DatasetDecodingError,
        match="trailing bytes",
    ):
        decode_handwriting_record(
            original_payload + b"unexpected"
        )


def test_reject_unsupported_protocol(
    original_payload: bytes,
) -> None:
    """Reject unsupported pickle protocol versions."""
    modified_payload = bytearray(original_payload)
    modified_payload[1] = 3

    with pytest.raises(
        DatasetDecodingError,
        match="protocol 4",
    ):
        decode_handwriting_record(bytes(modified_payload))


def test_reject_unsupported_opcode() -> None:
    """Reject instructions outside the supported opcode set."""
    payload = b"\x80\x04N."

    with pytest.raises(DatasetDecodingError):
        decode_handwriting_record(payload)


def test_reject_invalid_drawing_dimensions(
    original_payload: bytes,
) -> None:
    """Reject modified drawing dimensions."""
    modified_payload = bytearray(original_payload)

    instructions = list(
        pickletools.genops(original_payload)
    )

    for index, (opcode, _, _) in enumerate(instructions):
        if opcode.name == "TUPLE2":
            column_opcode, column_count, position = (
                instructions[index - 1]
            )

            assert column_opcode.name == "BININT1"
            assert column_count == 3

            modified_payload[position + 1] = 4
            break
    else:
        pytest.fail("Drawing shape metadata not found")

    with pytest.raises(
        DatasetDecodingError,
        match="exactly three columns",
    ):
        decode_handwriting_record(bytes(modified_payload))


def test_reject_invalid_alignment_dimensions(
    original_payload: bytes,
) -> None:
    """Reject alignment dimensions inconsistent with target text."""
    modified_payload = bytearray(original_payload)

    instructions = list(
        pickletools.genops(original_payload)
    )

    shape_count = 0

    for index, (opcode, _, _) in enumerate(instructions):
        if opcode.name != "TUPLE2":
            continue

        shape_count += 1

        if shape_count == 2:
            column_opcode, column_count, position = (
                instructions[index - 1]
            )

            assert column_opcode.name == "BININT1"
            assert column_count == 19

            modified_payload[position + 1] = 20
            break
    else:
        pytest.fail("Alignment shape metadata not found")

    with pytest.raises(
        DatasetDecodingError,
        match="Alignment dimensions",
    ):
        decode_handwriting_record(bytes(modified_payload))


@pytest.mark.parametrize(
    "sample_name",
    [
        "BRUSH/0/0",
        "BRUSH/0/0_resample20",
        "BRUSH/0/0_resample25",
    ],
)
def test_numerical_extraction_consistency(
    dataset_archive,
    sample_name: str,
) -> None:
    """Compare decoded arrays with independent buffer extraction."""
    payload = dataset_archive.read(sample_name)

    record = decode_handwriting_record(payload)

    numerical_buffers = [
        argument
        for opcode, argument, _ in pickletools.genops(payload)
        if opcode.name == "BINBYTES"
    ]

    expected_drawing = np.frombuffer(
        numerical_buffers[0],
        dtype="<f8",
    ).reshape(-1, 3)

    expected_alignment = np.frombuffer(
        numerical_buffers[1],
        dtype="<f8",
    ).reshape(
        len(expected_drawing),
        len(record.text),
    )

    np.testing.assert_array_equal(
        record.drawing,
        expected_drawing,
    )

    np.testing.assert_array_equal(
        record.alignment,
        expected_alignment,
    )
