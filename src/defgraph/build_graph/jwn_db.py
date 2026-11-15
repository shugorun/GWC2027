"""Read wnjpn.db: JWN's senses and the definition rows of both languages.

The database is opened read-only. JWN's headwords are the words whose
language is "jpn"; the definitions of both dictionaries are the
synset_def rows, "jpn" for JWN and "eng" for PWN (docs/preprocessing.md
§2).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from defgraph.graph.types import Pos, WordNet, parse_pos

# The language code of each dictionary in wnjpn.db.
LANGUAGE_CODES: dict[WordNet, str] = {"jwn": "jpn", "pwn": "eng"}
CHECKED_SOURCE = "hand"


@dataclass(frozen=True, slots=True)
class JwnSense:
    """A JWN sense; `is_checked` marks a sense a person confirmed (src "hand")."""

    lemma: str
    pos: Pos
    synset: str
    is_checked: bool


@dataclass(frozen=True, slots=True)
class DefinitionRow:
    """One synset_def row as stored; `row_order` is its place in the table."""

    synset: str
    sid: int
    text: str
    row_order: int


def open_database(db_path: Path) -> sqlite3.Connection:
    """Open wnjpn.db read-only.

    Parameters
    ----------
    db_path
        The path of wnjpn.db.

    Returns
    -------
    sqlite3.Connection
        A connection that cannot change the file.
    """
    return sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)


def read_jwn_senses(db_path: Path) -> tuple[JwnSense, ...]:
    """Read every Japanese sense.

    Parameters
    ----------
    db_path
        The path of wnjpn.db.

    Returns
    -------
    tuple[JwnSense, ...]
        One sense per (word, synset) pair of language "jpn", sorted by part
        of speech, lemma and synset.
    """
    query = (
        "select word.lemma, word.pos, sense.synset, sense.src"
        " from word join sense on word.wordid = sense.wordid"
        " where word.lang = 'jpn' and sense.lang = 'jpn'"
    )
    connection = open_database(db_path)
    try:
        rows = connection.execute(query).fetchall()
    finally:
        connection.close()
    senses = []
    for lemma, pos, synset, source in rows:
        senses.append(JwnSense(lemma, parse_pos(pos), synset, source == CHECKED_SOURCE))
    senses.sort(key=lambda sense: (sense.pos, sense.lemma, sense.synset))
    return tuple(senses)


def read_definition_rows(
    db_path: Path, dictionary: WordNet
) -> tuple[DefinitionRow, ...]:
    """Read the synset_def rows of one dictionary's language.

    Parameters
    ----------
    db_path
        The path of wnjpn.db.
    dictionary
        "jwn" for the Japanese rows, "pwn" for the English rows.

    Returns
    -------
    tuple[DefinitionRow, ...]
        Every row of that language, text as stored, in table order (by
        rowid).
    """
    query = (
        "select rowid, synset, sid, def from synset_def where lang = ? order by rowid"
    )
    connection = open_database(db_path)
    try:
        rows = connection.execute(query, (LANGUAGE_CODES[dictionary],)).fetchall()
    finally:
        connection.close()
    definition_rows = []
    for row_order, synset, sid, text in rows:
        definition_rows.append(DefinitionRow(synset, int(sid), text, row_order))
    return tuple(definition_rows)
