"""Keep and number the senses of the English Wiktionary (docs/wiktionary.md).

Nothing here reads or writes a file: wiktionary_io.py reads the entries of
the dump. A sense is kept when Wiktionary gives its entry one of the four
parts of speech, it is no form-of or alt-of sense, and it has a
definition. Its lemma is the entry's title spelled as PWN spells lemmas,
its definition its own text with the characters that the graph format
forbids taken out, and its synset a number of its own
(docs/graph_format.md §1, §2), with the page title of its entry beside it.
Everything dropped or changed is counted.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from defgraph.graph.types import (
    Node,
    Pos,
    Segment,
    Sense,
    check_text,
    make_pwn_style_lemma,
)

# Wiktionary's parts of speech (as wiktextract names them) that PWN has;
# a proper noun ("name") is a noun in PWN too. Senses of any other part of
# speech are dropped and counted by that part of speech.
POS_BY_WIKTIONARY_POS: dict[str, Pos] = {
    "adj": "a",
    "adv": "r",
    "name": "n",
    "noun": "n",
    "verb": "v",
}

ENTRIES_READ = "entries read"
SENSES_READ = "senses read"
SENSES_KEPT = "senses kept"
OTHER_POS_PREFIX = "senses dropped: part of speech "
FORM_OF_DROPPED = "senses dropped: form-of"
ALT_OF_DROPPED = "senses dropped: alt-of"
NO_DEFINITION_DROPPED = "senses dropped: no definition"
TITLE_DROPPED = "senses dropped: title not a lemma"
QUOTES_REMOVED = "definitions with double quotes removed"
SPACES_PUT = "definitions with characters made spaces"
DEFINITIONS_STRIPPED = "definitions stripped"
TITLES_MERGED = "titles spelled like another title"
# The counts every reading lists, 0 when nothing happened; the counts of
# other parts of speech are listed only for the parts of speech met.
READING_NAMES = (
    ENTRIES_READ,
    SENSES_READ,
    SENSES_KEPT,
    FORM_OF_DROPPED,
    ALT_OF_DROPPED,
    NO_DEFINITION_DROPPED,
    TITLE_DROPPED,
    QUOTES_REMOVED,
    SPACES_PUT,
    DEFINITIONS_STRIPPED,
    TITLES_MERGED,
)

# A double quote, which the graph format forbids and which is dropped.
DOUBLE_QUOTE = '"'
# The other characters the graph format forbids (tab, line breaks and the
# other control characters); each becomes a space.
CHARACTER_FOR_SPACE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]"
)
SPACE = " "


@dataclass(frozen=True, slots=True)
class WiktionarySense:
    """One sense of an entry, as the dump gives it.

    `definitions` are wiktextract's glosses: for a sense under another
    sense, the definitions of the senses above it come first and its own
    last. A form-of sense ("plural of dog") or an alt-of sense
    ("Alternative form of color") only points to another form of a word.
    """

    definitions: tuple[str, ...]
    is_form_of: bool
    is_alt_of: bool


@dataclass(frozen=True, slots=True)
class WiktionaryEntry:
    """One English entry of the dump: a title with one part of speech.

    `title` is the word the entry is about, from which its lemma is made.
    `page_title` is the title of the page the entry is on, which differs
    from the word only for a word that Wiktionary cannot use as a page
    title: its page lies under "Unsupported titles/" (C# is on
    "Unsupported titles/C`num`").
    """

    title: str
    wiktionary_pos: str
    senses: tuple[WiktionarySense, ...]
    page_title: str


@dataclass(frozen=True, slots=True)
class SynsetTitle:
    """The title of the Wiktionary page that the sense of a synset comes from.

    A lemma is lowercased and loses its accents, so only the page title
    names the page, whose history lists the authors of the definition.
    """

    synset: str
    page_title: str


@dataclass(frozen=True, slots=True)
class WiktionaryDictionary:
    """The senses kept, their segments and titles, and what happened.

    `senses` are sorted by part of speech, lemma and synset, and
    `segments` and `titles` by synset; each synset has one sense, one
    segment, numbered 0, and the page title of its entry.
    """

    senses: tuple[Sense, ...]
    segments: tuple[Segment, ...]
    titles: tuple[SynsetTitle, ...]
    counts: Counter[str]


@dataclass(frozen=True, slots=True)
class _KeptSense:
    """A sense kept, before it is numbered: its node, definition and titles."""

    node: Node
    definition: str
    title: str
    page_title: str


def keep_wiktionary_senses(entries: Iterable[WiktionaryEntry]) -> WiktionaryDictionary:
    """Keep the senses of the entries, clean their definitions and number them.

    Parameters
    ----------
    entries
        The English entries of the dump, in the dump's order.

    Returns
    -------
    WiktionaryDictionary
        The senses, segments and titles of wkt/all, and the counts of every
        entry and sense read, kept, dropped (by reason) and changed: every
        name of READING_NAMES, and one per other part of speech met.
    """
    counts: Counter[str] = Counter(dict.fromkeys(READING_NAMES, 0))
    kept_senses: list[_KeptSense] = []
    for entry in entries:
        counts[ENTRIES_READ] += 1
        counts[SENSES_READ] += len(entry.senses)
        kept_senses.extend(keep_entry_senses(entry, counts))
    counts[SENSES_KEPT] = len(kept_senses)
    counts[TITLES_MERGED] = count_merged_titles(kept_senses)
    senses, segments, titles = number_senses(kept_senses)
    return WiktionaryDictionary(senses, segments, titles, counts)


def keep_entry_senses(entry: WiktionaryEntry, counts: Counter[str]) -> list[_KeptSense]:
    """Keep the senses of one entry, adding what is dropped or changed to counts.

    Parameters
    ----------
    entry
        The entry.
    counts
        The counts to add to.

    Returns
    -------
    list[_KeptSense]
        The entry's senses that are kept, in the entry's order.
    """
    pos = POS_BY_WIKTIONARY_POS.get(entry.wiktionary_pos)
    if pos is None:
        counts[OTHER_POS_PREFIX + entry.wiktionary_pos] += len(entry.senses)
        return []
    lemma = make_pwn_style_lemma(entry.title)
    if not _is_valid_lemma(lemma):
        counts[TITLE_DROPPED] += len(entry.senses)
        return []
    kept_senses = []
    for sense in entry.senses:
        reason = find_drop_reason(sense)
        if reason is not None:
            counts[reason] += 1
            continue
        definition, changes = clean_definition(sense.definitions[-1])
        counts.update(changes)
        if not definition:
            counts[NO_DEFINITION_DROPPED] += 1
            continue
        node = Node(lemma, pos)
        kept_senses.append(_KeptSense(node, definition, entry.title, entry.page_title))
    return kept_senses


def _is_valid_lemma(lemma: str) -> bool:
    """Tell whether a lemma follows docs/graph_format.md §2."""
    try:
        check_text(lemma, "lemma")
    except ValueError:
        return False
    return True


def find_drop_reason(sense: WiktionarySense) -> str | None:
    """Return why a sense is dropped, or None if it is kept.

    Parameters
    ----------
    sense
        The sense.

    Returns
    -------
    str | None
        FORM_OF_DROPPED, ALT_OF_DROPPED or NO_DEFINITION_DROPPED, or None.
    """
    if sense.is_form_of:
        return FORM_OF_DROPPED
    if sense.is_alt_of:
        return ALT_OF_DROPPED
    if not sense.definitions:
        return NO_DEFINITION_DROPPED
    return None


def clean_definition(text: str) -> tuple[str, list[str]]:
    """Take the characters the graph format forbids out of a definition.

    Double quotes are dropped ("yes" becomes yes); a tab, a line break or
    another control character becomes a space; the ends are stripped.

    Parameters
    ----------
    text
        The definition as the dump gives it.

    Returns
    -------
    tuple[str, list[str]]
        The cleaned definition (empty if nothing is left), and the names of
        the changes made: QUOTES_REMOVED, SPACES_PUT, DEFINITIONS_STRIPPED.
    """
    changes = []
    if DOUBLE_QUOTE in text:
        text = text.replace(DOUBLE_QUOTE, "")
        changes.append(QUOTES_REMOVED)
    if CHARACTER_FOR_SPACE.search(text) is not None:
        text = CHARACTER_FOR_SPACE.sub(SPACE, text)
        changes.append(SPACES_PUT)
    stripped = text.strip()
    if stripped != text:
        changes.append(DEFINITIONS_STRIPPED)
    return stripped, changes


def count_merged_titles(kept_senses: Iterable[_KeptSense]) -> int:
    """Count the titles whose lemma another title of the same node already has.

    Parameters
    ----------
    kept_senses
        The senses kept.

    Returns
    -------
    int
        For each node, the number of titles of its kept senses minus one,
        summed: US and us under one node count 1.
    """
    titles_by_node: dict[Node, set[str]] = {}
    for kept_sense in kept_senses:
        titles_by_node.setdefault(kept_sense.node, set()).add(kept_sense.title)
    merged_count = 0
    for titles in titles_by_node.values():
        merged_count += len(titles) - 1
    return merged_count


def number_senses(
    kept_senses: list[_KeptSense],
) -> tuple[tuple[Sense, ...], tuple[Segment, ...], tuple[SynsetTitle, ...]]:
    """Give each kept sense a synset of its own and make its segment.

    The senses are numbered from 1 in the order of part of speech, lemma
    and dump order, so that the numbers follow the rows of senses.tsv.

    Parameters
    ----------
    kept_senses
        The senses kept, in the dump's order.

    Returns
    -------
    tuple[tuple[Sense, ...], tuple[Segment, ...], tuple[SynsetTitle, ...]]
        The senses, sorted by part of speech, lemma and synset, and their
        segments and the page titles of their entries, both sorted by synset;
        the k-th sense's synset is k written as eight digits, a hyphen and
        its part of speech.
    """
    dump_order = list(range(len(kept_senses)))
    dump_order.sort(
        key=lambda index: (kept_senses[index].node.pos, kept_senses[index].node.lemma)
    )
    senses = []
    segments = []
    titles = []
    for number, index in enumerate(dump_order, start=1):
        kept_sense = kept_senses[index]
        synset = f"{number:08d}-{kept_sense.node.pos}"
        senses.append(Sense(kept_sense.node, synset))
        segments.append(Segment(synset, 0, kept_sense.definition))
        titles.append(SynsetTitle(synset, kept_sense.page_title))
    segments.sort(key=lambda segment: segment.synset)
    titles.sort(key=lambda synset_title: synset_title.synset)
    return tuple(senses), tuple(segments), tuple(titles)


def keep_senses_of_nodes(
    senses: Iterable[Sense], nodes: Iterable[Node]
) -> tuple[Sense, ...]:
    """Keep the senses whose headword is one of the nodes.

    wkt/pwn_all and wkt/pwn_shared keep every sense of wkt/all whose
    headword is a node of pwn/all or of pwn/shared respectively
    (docs/graph_format.md §1).

    Parameters
    ----------
    senses
        The senses of wkt/all, sorted by part of speech, lemma and synset.
    nodes
        The nodes of the PWN graph.

    Returns
    -------
    tuple[Sense, ...]
        The senses kept, in the order given.
    """
    node_set = set(nodes)
    kept = []
    for sense in senses:
        if sense.node in node_set:
            kept.append(sense)
    return tuple(kept)
