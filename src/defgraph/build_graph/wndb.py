"""Read PWN's WNDB files: senses, glosses and exception lists.

These are the inputs of docs/preprocessing.md §2.

Only the lines of an index or data file that start with a lemma or an
offset are read; the license text at the top of each file starts with two
spaces and is skipped. Adjective satellites (synset type "s") count as
adjectives, so their synsets are named "<offset>-a".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from defgraph.graph.types import PARTS_OF_SPEECH, Pos, parse_pos

# The file name part of each part of speech: index.noun, data.noun, noun.exc.
FILE_WORDS: dict[Pos, str] = {"n": "noun", "v": "verb", "a": "adj", "r": "adv"}
_LICENSE_LINE_START = "  "


@dataclass(frozen=True, slots=True)
class PwnSense:
    """A PWN sense as the index file lists it; `is_first` marks the first sense."""

    lemma: str
    pos: Pos
    synset: str
    is_first: bool


def read_pwn_senses(dict_dir: Path) -> tuple[PwnSense, ...]:
    """Read every sense of the four index files.

    Parameters
    ----------
    dict_dir
        The folder that holds index.noun, index.verb, index.adj and
        index.adv.

    Returns
    -------
    tuple[PwnSense, ...]
        One sense per (lemma, synset) pair, by part of speech (n, v, a, r),
        then in the order of the index file; the first synset on a
        lemma's line is its first sense.
    """
    senses: list[PwnSense] = []
    for pos in PARTS_OF_SPEECH:
        for line in read_entry_lines(dict_dir / f"index.{FILE_WORDS[pos]}"):
            senses.extend(parse_index_line(line, pos))
    return tuple(senses)


def read_entry_lines(path: Path) -> list[str]:
    """Read the lines of an index or data file that are not license text.

    Parameters
    ----------
    path
        An index or data file.

    Returns
    -------
    list[str]
        Its lines in file order, without those that start with two spaces.
    """
    with path.open(encoding="utf-8") as wndb_file:
        lines = wndb_file.readlines()
    entry_lines = []
    for line in lines:
        if not line.startswith(_LICENSE_LINE_START):
            entry_lines.append(line)
    return entry_lines


def parse_index_line(line: str, pos: Pos) -> list[PwnSense]:
    """Read the senses on one line of an index file.

    A line is: lemma, pos, synset count, pointer count, the pointer
    symbols, sense count, tagged sense count, then the synset offsets.

    Parameters
    ----------
    line
        One line of index.<pos>.
    pos
        The part of speech of the file.

    Returns
    -------
    list[PwnSense]
        The lemma's senses in the order of the line.

    Raises
    ------
    ValueError
        If the line's part of speech is not the file's, or its synset
        count does not match its offsets.
    """
    fields = line.split()
    lemma = fields[0]
    if parse_pos(fields[1]) != pos:
        message = f"index line of {lemma!r} has part of speech {fields[1]!r}, not {pos}"
        raise ValueError(message)
    synset_count = int(fields[2])
    pointer_count = int(fields[3])
    offsets = fields[4 + pointer_count + 2 :]
    if len(offsets) != synset_count:
        message = (
            f"index line of {lemma!r} lists {len(offsets)} of {synset_count} synsets"
        )
        raise ValueError(message)
    senses = []
    for number, offset in enumerate(offsets):
        senses.append(PwnSense(lemma, pos, f"{offset}-{pos}", number == 0))
    return senses


def read_glosses(dict_dir: Path) -> dict[str, str]:
    """Read the gloss of every synset of the four data files.

    Parameters
    ----------
    dict_dir
        The folder that holds data.noun, data.verb, data.adj and data.adv.

    Returns
    -------
    dict[str, str]
        Synset name -> its gloss: the text after "|", with whitespace at
        both ends stripped.
    """
    glosses: dict[str, str] = {}
    for pos in PARTS_OF_SPEECH:
        for line in read_entry_lines(dict_dir / f"data.{FILE_WORDS[pos]}"):
            synset, gloss = parse_data_line(line)
            glosses[synset] = gloss
    return glosses


def parse_data_line(line: str) -> tuple[str, str]:
    """Read the synset name and the gloss of one line of a data file.

    Parameters
    ----------
    line
        One line of data.<pos>: offset, lexicographer file number, synset
        type, ..., then "|" and the gloss.

    Returns
    -------
    tuple[str, str]
        The synset name, such as "02084071-n" ("s" is written "a"), and the
        gloss with whitespace at both ends stripped.
    """
    head, gloss = line.split("|", 1)
    fields = head.split()
    synset_type = "a" if fields[2] == "s" else fields[2]
    pos = parse_pos(synset_type)
    return f"{fields[0]}-{pos}", gloss.strip()


def read_exception_lists(dict_dir: Path) -> dict[Pos, dict[str, tuple[str, ...]]]:
    """Read the four exception lists.

    Parameters
    ----------
    dict_dir
        The folder that holds noun.exc, verb.exc, adj.exc and adv.exc.

    Returns
    -------
    dict[Pos, dict[str, tuple[str, ...]]]
        Part of speech -> listed form -> its base forms, in the order of
        the file (a form listed twice gets its base forms in file order).
    """
    exceptions: dict[Pos, dict[str, tuple[str, ...]]] = {}
    for pos in PARTS_OF_SPEECH:
        path = dict_dir / f"{FILE_WORDS[pos]}.exc"
        exceptions[pos] = parse_exception_list(path.read_text(encoding="utf-8"))
    return exceptions


def parse_exception_list(text: str) -> dict[str, tuple[str, ...]]:
    """Read one exception list: a form, then its base forms, on each line.

    Parameters
    ----------
    text
        The whole file.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Listed form -> its base forms in file order; a form listed on two
        lines gets the base forms of both.
    """
    listed: dict[str, tuple[str, ...]] = {}
    for line in text.splitlines():
        fields = line.split()
        if fields:
            listed[fields[0]] = listed.get(fields[0], ()) + tuple(fields[1:])
    return listed
