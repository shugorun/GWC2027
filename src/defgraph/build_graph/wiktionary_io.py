"""Read the English entries of the wiktextract dump (docs/wiktionary.md).

The dump holds one JSON object per line for every language of the English
Wiktionary. It is read as it is, compressed, so it is never unpacked on
disk. Only the entries of English words (lang_code "en") are kept; a line
of another language, or one that is no entry (such as a redirect), has
another lang_code or none. The page title of every sense kept is written
to titles.tsv.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from defgraph.build_graph.wiktionary import (
    SynsetTitle,
    WiktionaryEntry,
    WiktionarySense,
)
from defgraph.common.file_io import write_tsv

DUMP_PATH = Path("wkt") / "raw-wiktextract-data.jsonl.gz"
ENGLISH_CODE = "en"
FORM_OF_TAG = "form-of"
ALT_OF_TAG = "alt-of"
TITLES_FILE = "titles.tsv"
TITLES_HEADER = ("synset", "title")


def get_dump_path(raw_dir: Path) -> Path:
    """Return the path of the wiktextract dump.

    Parameters
    ----------
    raw_dir
        The folder of the dictionaries, such as data/raw.

    Returns
    -------
    Path
        raw_dir/wkt/raw-wiktextract-data.jsonl.gz.
    """
    return raw_dir / DUMP_PATH


def read_english_entries(dump_path: Path) -> Iterator[WiktionaryEntry]:
    """Read the English entries of the dump one by one, in the dump's order.

    Parameters
    ----------
    dump_path
        The gzip-compressed JSON Lines file.

    Yields
    ------
    WiktionaryEntry
        Each entry whose lang_code is "en".

    Raises
    ------
    ValueError
        If a line is no JSON object, or an English entry lacks its word,
        its part of speech or its list of senses.
    """
    with gzip.open(dump_path, mode="rt", encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, start=1):
            record = json.loads(line)
            if not isinstance(record, dict):
                message = f"{dump_path}:{line_number}: not a JSON object"
                raise ValueError(message)
            if record.get("lang_code") != ENGLISH_CODE:
                continue
            yield parse_entry(record, f"{dump_path}:{line_number}")


def parse_entry(record: dict[str, object], place: str) -> WiktionaryEntry:
    """Read one English entry.

    Parameters
    ----------
    record
        The entry's JSON object.
    place
        Where the entry is, for the error message: the file and line.

    Returns
    -------
    WiktionaryEntry
        Its title (wiktextract's "word"), part of speech, senses and page
        title (wiktextract's "original_title", which it writes only when
        the page title is not the word).

    Raises
    ------
    ValueError
        If the word, the part of speech or the original title is not a
        string, or the senses are not a list of JSON objects.
    """
    title = record.get("word")
    wiktionary_pos = record.get("pos")
    sense_records = record.get("senses")
    if not isinstance(title, str) or not isinstance(wiktionary_pos, str):
        message = f"{place}: an English entry without its word or part of speech"
        raise ValueError(message)
    if not isinstance(sense_records, list):
        message = f"{place}: an English entry without a list of senses"
        raise ValueError(message)
    senses = []
    for sense_record in sense_records:
        if not isinstance(sense_record, dict):
            message = f"{place}: a sense that is not a JSON object"
            raise ValueError(message)
        senses.append(parse_sense(sense_record, place))
    page_title = record.get("original_title", title)
    if not isinstance(page_title, str):
        message = f"{place}: an English entry whose original_title is not a string"
        raise ValueError(message)
    return WiktionaryEntry(title, wiktionary_pos, tuple(senses), page_title)


def parse_sense(record: dict[str, object], place: str) -> WiktionarySense:
    """Read one sense: its definitions and whether it is form-of or alt-of.

    A sense is form-of (or alt-of) when it has the tag "form-of" ("alt-of")
    or the list "form_of" ("alt_of") of the words it points to. Glosses or
    tags that are not a list of strings stop the run (read_strings).

    Parameters
    ----------
    record
        The sense's JSON object.
    place
        Where its entry is, for the error message.

    Returns
    -------
    WiktionarySense
        Its glosses (none when it has none) and its two marks.
    """
    definitions = read_strings(record.get("glosses", []), f"{place}: glosses")
    tags = read_strings(record.get("tags", []), f"{place}: tags")
    is_form_of = FORM_OF_TAG in tags or "form_of" in record
    is_alt_of = ALT_OF_TAG in tags or "alt_of" in record
    return WiktionarySense(definitions, is_form_of=is_form_of, is_alt_of=is_alt_of)


def read_strings(value: object, place: str) -> tuple[str, ...]:
    """Read a JSON list of strings.

    Parameters
    ----------
    value
        The JSON value.
    place
        What the value is, for the error message.

    Returns
    -------
    tuple[str, ...]
        The strings, in order.

    Raises
    ------
    ValueError
        If the value is not a list of strings.
    """
    if not isinstance(value, list):
        message = f"{place} is not a list"
        raise ValueError(message)
    strings = []
    for item in value:
        if not isinstance(item, str):
            message = f"{place} holds a value that is not a string"
            raise ValueError(message)
        strings.append(item)
    return tuple(strings)


def write_titles(out_dir: Path, titles: Iterable[SynsetTitle]) -> None:
    """Write titles.tsv: the page title of every synset, sorted by synset.

    Its columns are synset and title, the page title of the synset's
    entry (WiktionaryEntry.page_title). The page is
    https://en.wiktionary.org/wiki/<page title>, with "_" for each space and
    percent-encoded as in the path of a URL ("?" as "%3F", "%" as "%25");
    its history lists the authors of the definition.

    Parameters
    ----------
    out_dir
        The folder of the counts of reading the dump. It must exist.
    titles
        The page title of each synset of wkt/all.
    """
    rows = []
    for synset_title in titles:
        rows.append([synset_title.synset, synset_title.page_title])
    rows.sort()
    write_tsv(out_dir / TITLES_FILE, TITLES_HEADER, rows)
