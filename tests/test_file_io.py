"""Tests for src/defgraph/common/file_io.py.

The expected bytes are written out by hand from the module's docstrings.
The SHA-256 values are the published examples of FIPS 180-2 ("abc" and one
million "a").
"""

import csv
import hashlib

import pytest

from defgraph.common.file_io import (
    compute_sha256,
    partial_path,
    remove_partial_files,
    write_tsv,
)


def test_a_tsv_file_is_utf8_with_tabs_and_crlf_and_nothing_quoted(tmp_path):
    path = tmp_path / "words.tsv"
    write_tsv(path, ("lemma", "pos"), [["o'clock", "r"], ["犬", "n"]])
    assert path.read_bytes() == "lemma\tpos\r\no'clock\tr\r\n犬\tn\r\n".encode()
    assert not partial_path(path).exists()


def test_a_row_of_another_length_than_the_header_stops_the_writing(tmp_path):
    path = tmp_path / "words.tsv"
    with pytest.raises(ValueError, match="a row of 1 values under 2"):
        write_tsv(path, ("lemma", "pos"), [["dog", "n"], ["cat"]])
    assert not path.exists()


def test_a_value_with_a_tab_or_a_line_break_stops_the_writing(tmp_path):
    path = tmp_path / "words.tsv"
    for value in ["hot\tdog", "hot\ndog", "hot\rdog"]:
        with pytest.raises(csv.Error):
            write_tsv(path, ("lemma", "pos"), [[value, "n"]])
    assert not path.exists()


def test_a_new_file_takes_the_place_of_the_old_one(tmp_path):
    path = tmp_path / "words.tsv"
    write_tsv(path, ("lemma",), [["dog"]])
    write_tsv(path, ("lemma",), [["cat"]])
    assert path.read_bytes() == b"lemma\r\ncat\r\n"


def test_the_sha256_of_a_file_is_that_of_its_bytes(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert compute_sha256(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_a_file_longer_than_a_chunk_is_hashed_whole(tmp_path):
    # Three million "a": the first million is the FIPS example; the whole is
    # checked against hashlib on the bytes at once.
    path = tmp_path / "a.txt"
    path.write_bytes(b"a" * 1_000_000)
    assert compute_sha256(path) == (
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    )
    path.write_bytes(b"a" * 3_000_000)
    assert compute_sha256(path) == hashlib.sha256(b"a" * 3_000_000).hexdigest()


def test_only_the_partial_files_of_a_folder_are_removed(tmp_path):
    (tmp_path / "edges.tsv.partial").write_bytes(b"cut")
    (tmp_path / "graph.json.partial").write_bytes(b"cut")
    (tmp_path / "edges.tsv").write_bytes(b"whole")
    (tmp_path / "partial.tsv").write_bytes(b"whole")
    assert remove_partial_files(tmp_path) == 2
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "edges.tsv",
        "partial.tsv",
    ]


def test_a_missing_folder_has_no_partial_file(tmp_path):
    assert remove_partial_files(tmp_path / "missing") == 0
