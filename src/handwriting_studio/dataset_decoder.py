
"""Decode BRUSH handwriting records without executing pickle instructions.

The decoder supports the observed protocol 4 serialization format used
by the BRUSH dataset. Numerical arrays are constructed directly from
their serialized metadata and byte buffers.

Numerical and semantic validation of decoded handwriting records is
performed by a separate component.
"""

from dataclasses import dataclass
import pickletools

import numpy as np
from numpy.typing import NDArray


FLOAT_DATA_TYPE = np.dtype("<f8")

INTEGER_OPCODES = frozenset({
    "BININT1",
    "BININT2",
    "BININT"
})

EXPECTED_SERIALIZATION_STRINGS = (
    "numpy.core.multiarray",
    "_reconstruct",
    "numpy",
    "ndarray",
    "dtype",
    "f8",
    "<",
    "f8"
)

ALLOWED_OPCODES = frozenset({
    "PROTO",
    "FRAME",
    "EMPTY_LIST",
    "MEMOIZE",
    "MARK",
    "SHORT_BINUNICODE",
    "STACK_GLOBAL",
    "BININT1",
    "BININT2",
    "BININT",
    "TUPLE1",
    "TUPLE2",
    "TUPLE3",
    "TUPLE",
    "SHORT_BINBYTES",
    "BINBYTES",
    "REDUCE",
    "BINGET",
    "NEWFALSE",
    "NEWTRUE",
    "NONE",
    "BUILD",
    "APPENDS",
    "STOP"
})


class DatasetDecodingError(ValueError):
    """Raised when a BRUSH record cannot be decoded."""


@dataclass(frozen=True)
class HandwritingRecord:
    """Decoded handwriting record.

    Attributes:
        text: Target character sequence.
        drawing: Array of shape (number_of_points, 3), containing
            x coordinates, y coordinates, and stroke-ending indicators.
        alignment: Array of shape
            (number_of_points, number_of_characters), associating
            pen points with characters in the target text.

    Arrays reference immutable numerical byte buffers.
    """

    text: str
    drawing: NDArray[np.float64]
    alignment: NDArray[np.float64]


def parse_serialization(
    payload: bytes,
) -> list[tuple[str, object]]:
    """Extract supported pickle opcodes and their arguments.

    Pickle instructions are inspected as data and are never executed.
    Frame boundaries and memoization instructions are omitted from the
    returned list to simplify numerical metadata extraction.

    Args:
        payload: Serialized BRUSH handwriting record.

    Returns:
        Ordered list of opcode names and arguments.

    Raises:
        DatasetDecodingError: If serialization is malformed or
            contains unsupported instructions.
    """
    instructions = []
    stop_position = None

    try:
        for opcode, argument, position in pickletools.genops(payload):
            if opcode.name not in ALLOWED_OPCODES:
                raise DatasetDecodingError(
                    f"Unsupported opcode: {opcode.name}"
                )

            if opcode.name not in {"FRAME", "MEMOIZE"}:
                instructions.append((opcode.name, argument))

            if opcode.name == "STOP":
                stop_position = position

    except DatasetDecodingError:
        raise

    except (ValueError, TypeError, OverflowError) as error:
        raise DatasetDecodingError(
            "Malformed serialized handwriting record"
        ) from error

    if not instructions or instructions[0] != ("PROTO", 4):
        raise DatasetDecodingError(
            "Only pickle protocol 4 is supported"
        )

    if stop_position != len(payload) - 1:
        raise DatasetDecodingError(
            "Missing termination or unexpected trailing bytes"
        )

    if len(instructions) < 3 or instructions[1] != (
        "EMPTY_LIST", None
    ):
        raise DatasetDecodingError(
            "Unexpected record container"
        )

    if instructions[-2:] != [
        ("APPENDS", None),
        ("STOP", None)
    ]:
        raise DatasetDecodingError(
            "Unexpected record termination"
        )

    return instructions


def extract_array_shapes(
    instructions: list[tuple[str, object]],
) -> list[tuple[int, int]]:
    """Extract explicitly declared two-dimensional array shapes.

    The observed NumPy array state stores a version indicator followed
    by the row count, column count, and TUPLE2 instruction.

    Args:
        instructions: Parsed serialization instructions.

    Returns:
        Array shapes in serialization order.

    Raises:
        DatasetDecodingError: If declared shapes are invalid.
    """
    shapes = []

    for index, instruction in enumerate(instructions):
        if instruction[0] != "TUPLE2":
            continue

        if index < 4:
            raise DatasetDecodingError(
                "Incomplete array shape metadata"
            )

        state_marker = instructions[index - 4]
        state_version = instructions[index - 3]
        row_instruction = instructions[index - 2]
        column_instruction = instructions[index - 1]

        if (
            state_marker[0] != "MARK"
            or state_version[0] not in INTEGER_OPCODES
            or state_version[1] != 1
            or row_instruction[0] not in INTEGER_OPCODES
            or column_instruction[0] not in INTEGER_OPCODES
        ):
            raise DatasetDecodingError(
                "Unexpected array shape metadata"
            )

        number_of_rows = int(row_instruction[1])
        number_of_columns = int(column_instruction[1])

        if number_of_rows <= 0 or number_of_columns <= 0:
            raise DatasetDecodingError(
                "Array dimensions must be positive"
            )

        shapes.append((number_of_rows, number_of_columns))

    return shapes


def construct_array(
    numerical_buffer: bytes,
    shape: tuple[int, int]
) -> NDArray[np.float64]:
    """Construct a float64 array from a validated numerical buffer.

    Args:
        numerical_buffer: Serialized numerical values.
        shape: Declared two-dimensional array shape.

    Returns:
        Read-only NumPy array in C memory order.

    Raises:
        DatasetDecodingError: If buffer size does not match the
            declared array dimensions.
    """
    number_of_rows, number_of_columns = shape

    expected_buffer_size = (
        number_of_rows
        * number_of_columns
        * FLOAT_DATA_TYPE.itemsize
    )

    if len(numerical_buffer) != expected_buffer_size:
        raise DatasetDecodingError(
            "Numerical buffer size does not match declared shape: "
            f"expected {expected_buffer_size} bytes, "
            f"received {len(numerical_buffer)} bytes"
        )

    return np.frombuffer(
        numerical_buffer,
        dtype=FLOAT_DATA_TYPE,
    ).reshape(shape, order="C")


def decode_handwriting_record(
    payload: bytes,
) -> HandwritingRecord:
    """Decode an original or resampled BRUSH handwriting record.

    Args:
        payload: Serialized handwriting record read from the dataset.

    Returns:
        HandwritingRecord containing text, drawing, and alignment.

    Raises:
        DatasetDecodingError: If the record does not conform to
            the supported BRUSH numerical representation.
    """
    instructions = parse_serialization(payload)

    strings = [
        argument
        for opcode, argument in instructions
        if opcode == "SHORT_BINUNICODE"
    ]

    if len(strings) != 9:
        raise DatasetDecodingError(
            "Unexpected serialization string count"
        )

    if tuple(strings[1:]) != EXPECTED_SERIALIZATION_STRINGS:
        raise DatasetDecodingError(
            "Unsupported serialization metadata"
        )

    text = strings[0]

    if not text:
        raise DatasetDecodingError("Empty target text")

    if instructions[2:4] != [
        ("MARK", None),
        ("SHORT_BINUNICODE", text),
    ]:
        raise DatasetDecodingError(
            "Unexpected text field location"
        )

    array_shapes = extract_array_shapes(instructions)

    if len(array_shapes) != 2:
        raise DatasetDecodingError(
            "Expected exactly two declared array shapes"
        )

    drawing_shape, alignment_shape = array_shapes

    if drawing_shape[1] != 3:
        raise DatasetDecodingError(
            "Drawing must contain exactly three columns"
        )

    number_of_points = drawing_shape[0]
    number_of_characters = len(text)

    if alignment_shape != (
        number_of_points,
        number_of_characters,
    ):
        raise DatasetDecodingError(
            "Alignment dimensions do not match drawing and text"
        )

    numerical_buffers = []

    for index, (opcode, argument) in enumerate(instructions):
        if opcode != "BINBYTES":
            continue

        # The array memory-order flag precedes the numerical buffer.
        # NEWFALSE indicates C order in the observed NumPy array state.
        if index < 2 or instructions[index - 2:index] != [
            ("BUILD", None),
            ("NEWFALSE", None)
        ]:
            raise DatasetDecodingError(
                "Unsupported array memory order or layout"
            )

        numerical_buffers.append(argument)

    if len(numerical_buffers) != 2:
        raise DatasetDecodingError(
            "Expected exactly two numerical buffers"
        )

    drawing = construct_array(
        numerical_buffers[0],
        drawing_shape
    )

    alignment = construct_array(
        numerical_buffers[1],
        alignment_shape
    )

    return HandwritingRecord(
        text=text,
        drawing=drawing,
        alignment=alignment
    )
