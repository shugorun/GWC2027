"""Read TSV files, and write result files whole or not at all."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable, Iterator
from pathlib import Path

# Large files (models, dictionaries) are hashed in pieces of this size.
HASH_CHUNK_SIZE = 1 << 20
PARTIAL_SUFFIX = ".partial"


def partial_path(file_path: Path) -> Path:
    """Return where a file is written before it takes the place of the old one.

    Every result file is written under this name first, in the same
    folder, and then moved into place with Path.replace. A run stopped
    half-way then leaves the old file whole instead of a cut one that a
    later run would half-read. The same folder matters on Windows, where
    moving a file onto another drive is a copy, not one step.

    Parameters
    ----------
    file_path
        The path the result file has in the end.

    Returns
    -------
    Path
        The same path with ".partial" added to the file name.
    """
    return file_path.with_name(file_path.name + PARTIAL_SUFFIX)


def remove_partial_files(folder: Path) -> int:
    """Delete the partial files a stopped run left in a folder.

    Parameters
    ----------
    folder
        A folder of results; it need not exist.

    Returns
    -------
    int
        How many partial files were deleted.
    """
    if not folder.is_dir():
        return 0
    removed_count = 0
    for path in sorted(folder.glob("*" + PARTIAL_SUFFIX)):
        path.unlink()
        removed_count += 1
    return removed_count


def write_tsv(path: Path, header: tuple[str, ...], rows: Iterable[list[str]]) -> None:
    """Write a header and rows as UTF-8 TSV with CRLF, never quoting a value.

    The file is written under partial_path() first and then moved into
    place, so it is whole or not there at all.

    Parameters
    ----------
    path
        The file to write. Its folder must exist.
    header
        The column names.
    rows
        The rows, each with as many values as the header, in the order to
        write them.

    Raises
    ------
    ValueError
        If a row has another number of values than the header.
    """
    with partial_path(path).open("w", encoding="utf-8", newline="") as file:
        # With QUOTE_NONE and no escape character, the writer raises
        # csv.Error for a value holding a tab or a line break.
        writer = csv.writer(
            file, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\r\n"
        )
        writer.writerow(header)
        for row in rows:
            if len(row) != len(header):
                message = f"{path}: a row of {len(row)} values under {len(header)}"
                raise ValueError(message)
            writer.writerow(row)
    partial_path(path).replace(path)


def read_tsv(path: Path, header: tuple[str, ...]) -> list[list[str]]:
    """Read the rows of a TSV file after checking its header.

    Parameters
    ----------
    path
        The file.
    header
        The column names it must start with.

    Returns
    -------
    list[list[str]]
        Its rows after the header, each with as many values as the header.
        A different header or a row of another length stops the run
        (iterate_tsv).
    """
    return list(iterate_tsv(path, header))


def iterate_tsv(path: Path, header: tuple[str, ...]) -> Iterator[list[str]]:
    """Read the rows of a TSV file one by one, after checking its header.

    A file too large to hold in memory is read this way.

    Parameters
    ----------
    path
        The file.
    header
        The column names it must start with.

    Yields
    ------
    list[str]
        Each row after the header, in file order.

    Raises
    ------
    ValueError
        If the header differs or a row has another number of values.
    """
    with path.open(encoding="utf-8", newline="") as tsv_file:
        rows = csv.reader(tsv_file, delimiter="\t", quoting=csv.QUOTE_NONE)
        first_row = next(rows, None)
        if first_row is None or tuple(first_row) != header:
            message = f"{path}: its header is not {header}"
            raise ValueError(message)
        for values in rows:
            if len(values) != len(header):
                message = f"{path}: a row of {len(values)} values under {len(header)}"
                raise ValueError(message)
            yield values


def compute_sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes.

    Parameters
    ----------
    path
        The file.

    Returns
    -------
    str
        The digest as 64 lowercase hexadecimal digits.
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        chunk = file.read(HASH_CHUNK_SIZE)
        while chunk:
            digest.update(chunk)
            chunk = file.read(HASH_CHUNK_SIZE)
    return digest.hexdigest()
