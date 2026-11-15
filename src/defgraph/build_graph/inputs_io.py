"""Read the dictionary files that both preprocessing scripts start from.

The segments of a dictionary come from wnjpn.db, with PWN's WNDB glosses
telling which English row holds the whole gloss (docs/preprocessing.md
§2). Only the segments of synsets that have a sense in the dictionary are
kept: wnjpn.db holds Japanese rows for every synset, but about half of
them have no Japanese sense and belong to no JWN graph. Each script also
records the SHA-256 of every file it reads.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from defgraph.build_graph.events import Event
from defgraph.build_graph.jwn_db import read_definition_rows, read_jwn_senses
from defgraph.build_graph.segments import make_jwn_segments, make_pwn_segments
from defgraph.build_graph.selection import keep_jwn_senses, keep_pwn_senses
from defgraph.build_graph.wndb import FILE_WORDS, read_glosses, read_pwn_senses
from defgraph.common.file_io import compute_sha256
from defgraph.graph.rules import select_segments
from defgraph.graph.types import PARTS_OF_SPEECH, Segment, Sense, WordNet

DATABASE_PATH = Path("jwn") / "wnjpn.db"
WNDB_DIR = Path("pwn") / "dict"


def get_database_path(raw_dir: Path) -> Path:
    """Return the path of wnjpn.db.

    Parameters
    ----------
    raw_dir
        The folder of the raw data, such as data/raw.

    Returns
    -------
    Path
        raw_dir/jwn/wnjpn.db.
    """
    return raw_dir / DATABASE_PATH


def get_wndb_dir(raw_dir: Path) -> Path:
    """Return the folder of PWN's WNDB files.

    Parameters
    ----------
    raw_dir
        The folder of the raw data.

    Returns
    -------
    Path
        raw_dir/pwn/dict.
    """
    return raw_dir / WNDB_DIR


def read_all_senses(raw_dir: Path, dictionary: WordNet) -> tuple[Sense, ...]:
    """Read every sense of a dictionary (the senses of its all graphs).

    Parameters
    ----------
    raw_dir
        The folder of the raw data.
    dictionary
        "jwn" or "pwn".

    Returns
    -------
    tuple[Sense, ...]
        The senses, sorted by part of speech, lemma and synset.
    """
    if dictionary == "jwn":
        return keep_jwn_senses(read_jwn_senses(get_database_path(raw_dir)), "all")
    pwn_senses = read_pwn_senses(get_wndb_dir(raw_dir))
    return keep_pwn_senses(pwn_senses, "all", set())


def read_segments(
    raw_dir: Path, dictionary: WordNet
) -> tuple[tuple[Segment, ...], list[Event]]:
    """Read the definitions of a dictionary and make the segments its graphs use.

    Parameters
    ----------
    raw_dir
        The folder of the raw data.
    dictionary
        "jwn" or "pwn".

    Returns
    -------
    tuple[tuple[Segment, ...], list[Event]]
        The segments of the synsets that have a sense in the dictionary,
        sorted by synset and number, and the events of making every
        segment (see segments.py); the events of a segment left out are
        counted in no graph.
    """
    rows = read_definition_rows(get_database_path(raw_dir), dictionary)
    if dictionary == "jwn":
        segments, events = make_jwn_segments(rows)
    else:
        glosses = read_glosses(get_wndb_dir(raw_dir))
        segments, events = make_pwn_segments(rows, glosses)
    kept_segments = select_segments(segments, read_all_senses(raw_dir, dictionary))
    return kept_segments, events


def list_segment_files(raw_dir: Path, dictionary: WordNet) -> list[Path]:
    """List the files read_segments reads.

    Parameters
    ----------
    raw_dir
        The folder of the raw data.
    dictionary
        "jwn" or "pwn".

    Returns
    -------
    list[Path]
        wnjpn.db, and for PWN the four data files and the four index files.
    """
    paths = [get_database_path(raw_dir)]
    if dictionary == "pwn":
        for pos in PARTS_OF_SPEECH:
            paths.append(get_wndb_dir(raw_dir) / f"data.{FILE_WORDS[pos]}")
        for pos in PARTS_OF_SPEECH:
            paths.append(get_wndb_dir(raw_dir) / f"index.{FILE_WORDS[pos]}")
    return paths


def list_dictionary_files(raw_dir: Path) -> list[Path]:
    """List every dictionary file the graph build reads.

    Parameters
    ----------
    raw_dir
        The folder of the raw data.

    Returns
    -------
    list[Path]
        wnjpn.db, then PWN's index, data and exception files.
    """
    paths = [get_database_path(raw_dir)]
    for pos in PARTS_OF_SPEECH:
        word = FILE_WORDS[pos]
        for name in (f"index.{word}", f"data.{word}", f"{word}.exc"):
            paths.append(get_wndb_dir(raw_dir) / name)
    return paths


def compute_input_sha256(paths: Iterable[Path]) -> dict[str, str]:
    """Hash input files for a run record.

    Parameters
    ----------
    paths
        The files, as given on the command line or built from it.

    Returns
    -------
    dict[str, str]
        Each path, written with "/", -> the SHA-256 of its bytes.
    """
    sha256_by_path = {}
    for path in paths:
        sha256_by_path[path.as_posix()] = compute_sha256(path)
    return sha256_by_path
