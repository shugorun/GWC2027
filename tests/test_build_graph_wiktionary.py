"""Tests for src/defgraph/build_graph/wiktionary.py and wiktionary_io.py.

The entries below are made up for these tests. Every expected sense,
segment and count is worked out by hand from the rules of
docs/wiktionary.md, as the comments show.
"""

import gzip
import json
from collections import Counter

import pytest

from defgraph.build_graph.wiktionary import (
    ALT_OF_DROPPED,
    DEFINITIONS_STRIPPED,
    ENTRIES_READ,
    FORM_OF_DROPPED,
    NO_DEFINITION_DROPPED,
    OTHER_POS_PREFIX,
    QUOTES_REMOVED,
    SENSES_KEPT,
    SENSES_READ,
    SPACES_PUT,
    TITLE_DROPPED,
    TITLES_MERGED,
    SynsetTitle,
    WiktionaryEntry,
    WiktionarySense,
    clean_definition,
    keep_wiktionary_senses,
)
from defgraph.build_graph.wiktionary_io import read_english_entries
from defgraph.graph.types import Node, Segment, Sense


def sense(*definitions, is_form_of=False, is_alt_of=False):
    return WiktionarySense(definitions, is_form_of=is_form_of, is_alt_of=is_alt_of)


def entry(title, wiktionary_pos, *senses):
    """Make an entry on the page that its own word names, as almost all are."""
    return WiktionaryEntry(title, wiktionary_pos, senses, page_title=title)


ENTRIES = (
    entry(
        "dog", "noun", sense("An animal that barks."), sense("A food.", 'A "hot dog".')
    ),
    entry("dogs", "noun", sense("plural of dog", is_form_of=True)),
    entry("Café", "noun", sense("A small restaurant.\t")),
    entry("cafe", "noun", sense("A coffee shop.")),
    entry("colour", "noun", sense("Alternative form of color", is_alt_of=True)),
    entry("of", "prep", sense("From."), sense("About.")),
    entry("bark", "verb", sense("To make the sound of a dog.")),
    entry("x", "noun", sense()),
    entry("a\tb", "noun", sense("A title with a tab.")),
    entry("quote", "noun", sense('"')),
)


def test_the_senses_kept_are_numbered_by_part_of_speech_lemma_and_dump_order():
    # By hand. Kept, in dump order: dog (2 senses), Café, cafe, bark. Café
    # and cafe both become the lemma cafe. Sorted by part of speech, lemma
    # and dump order: cafe (Café), cafe (cafe), dog, dog, bark.
    dictionary = keep_wiktionary_senses(ENTRIES)
    cafe, dog, bark = Node("cafe", "n"), Node("dog", "n"), Node("bark", "v")
    assert dictionary.senses == (
        Sense(cafe, "00000001-n"),
        Sense(cafe, "00000002-n"),
        Sense(dog, "00000003-n"),
        Sense(dog, "00000004-n"),
        Sense(bark, "00000005-v"),
    )
    # The tab of Café's definition became a space and was stripped; dog's
    # second sense keeps its own (last) definition without the quotes.
    assert dictionary.segments == (
        Segment("00000001-n", 0, "A small restaurant."),
        Segment("00000002-n", 0, "A coffee shop."),
        Segment("00000003-n", 0, "An animal that barks."),
        Segment("00000004-n", 0, "A hot dog."),
        Segment("00000005-v", 0, "To make the sound of a dog."),
    )


def test_each_synset_keeps_the_title_of_its_entry_not_its_lemma():
    # By hand, in the order of the synsets above: Café and cafe share the
    # lemma cafe, but each synset keeps the title of its own entry.
    dictionary = keep_wiktionary_senses(ENTRIES)
    assert dictionary.titles == (
        SynsetTitle("00000001-n", "Café"),
        SynsetTitle("00000002-n", "cafe"),
        SynsetTitle("00000003-n", "dog"),
        SynsetTitle("00000004-n", "dog"),
        SynsetTitle("00000005-v", "bark"),
    )


def test_a_synset_keeps_the_title_of_its_page_and_its_lemma_comes_from_the_word():
    # By hand: C# is on the page "Unsupported titles/C`num`", and the dump
    # writes its word as C`num`. The lemma is the word lowercased, c`num`,
    # which sorts before dog, so its synset is 00000001-n; dog's page is
    # named by its word.
    entries = [
        WiktionaryEntry(
            "C`num`",
            "name",
            (sense("A programming language."),),
            page_title="Unsupported titles/C`num`",
        ),
        entry("dog", "noun", sense("An animal.")),
    ]
    dictionary = keep_wiktionary_senses(entries)
    assert dictionary.senses == (
        Sense(Node("c`num`", "n"), "00000001-n"),
        Sense(Node("dog", "n"), "00000002-n"),
    )
    assert dictionary.titles == (
        SynsetTitle("00000001-n", "Unsupported titles/C`num`"),
        SynsetTitle("00000002-n", "dog"),
    )


def test_every_sense_read_is_kept_or_dropped_once_and_changes_are_counted():
    # By hand: 10 entries; senses 2+1+1+1+1+2+1+1+1+1 = 12 = 5 kept +
    # form-of 1 (dogs) + alt-of 1 (colour) + prep 2 (of) + no definition 2
    # (x, and quote, whose definition is only a double quote) + title 1
    # (the tab of "a\tb"). Quotes were removed from dog's and quote's
    # definitions; Café's tab became a space and its end was stripped; cafe
    # is a second title of the lemma cafe.
    dictionary = keep_wiktionary_senses(ENTRIES)
    assert dictionary.counts == Counter(
        {
            ENTRIES_READ: 10,
            SENSES_READ: 12,
            SENSES_KEPT: 5,
            FORM_OF_DROPPED: 1,
            ALT_OF_DROPPED: 1,
            OTHER_POS_PREFIX + "prep": 2,
            NO_DEFINITION_DROPPED: 2,
            TITLE_DROPPED: 1,
            QUOTES_REMOVED: 2,
            SPACES_PUT: 1,
            DEFINITIONS_STRIPPED: 1,
            TITLES_MERGED: 1,
        }
    )


def test_a_proper_noun_is_a_noun_and_a_phrase_is_dropped():
    entries = [
        entry("Paris", "name", sense("The capital of France.")),
        entry("by the way", "phrase", sense("Incidentally.")),
    ]
    dictionary = keep_wiktionary_senses(entries)
    assert dictionary.senses == (Sense(Node("paris", "n"), "00000001-n"),)
    assert dictionary.counts[OTHER_POS_PREFIX + "phrase"] == 1


@pytest.mark.parametrize(
    ("text", "cleaned", "changes"),
    [
        # By hand from the rules: nothing to change, then each rule alone.
        ("A dog.", "A dog.", []),
        ('Used to say "yes".', "Used to say yes.", [QUOTES_REMOVED]),
        ("A\tdog.", "A dog.", [SPACES_PUT]),
        ("A dog.\N{LINE SEPARATOR}", "A dog.", [SPACES_PUT, DEFINITIONS_STRIPPED]),
        ("  A dog.", "A dog.", [DEFINITIONS_STRIPPED]),
        ('""', "", [QUOTES_REMOVED]),
    ],
)
def test_a_definition_loses_only_the_characters_the_format_forbids(
    text, cleaned, changes
):
    assert clean_definition(text) == (cleaned, changes)


def write_dump(path, records):
    with gzip.open(path, mode="wt", encoding="utf-8") as dump:
        for record in records:
            dump.write(json.dumps(record) + "\n")


def test_the_reader_keeps_english_entries_and_reads_their_marks(tmp_path):
    path = tmp_path / "dump.jsonl.gz"
    write_dump(
        path,
        [
            {
                "word": "dog",
                "lang_code": "en",
                "pos": "noun",
                "senses": [
                    {"glosses": ["An animal."]},
                    {"glosses": ["dogs"], "tags": ["form-of", "plural"]},
                ],
            },
            {"word": "chien", "lang_code": "fr", "pos": "noun", "senses": []},
            {"title": "Dog", "redirect": "dog"},
            {
                "word": "colour",
                "lang_code": "en",
                "pos": "noun",
                "senses": [
                    {
                        "glosses": ["Alternative form of color"],
                        "alt_of": [{"word": "color"}],
                    }
                ],
            },
            {
                "word": "x",
                "lang_code": "en",
                "pos": "noun",
                "senses": [{"tags": ["no-gloss"]}],
            },
            {
                "word": "C`num`",
                "original_title": "Unsupported titles/C`num`",
                "lang_code": "en",
                "pos": "name",
                "senses": [{"glosses": ["A programming language."]}],
            },
        ],
    )
    # By hand: the French entry and the redirect are no English entries; a
    # form-of sense is marked by its tag, an alt-of sense by its list. An
    # entry without original_title is on the page its word names; C`num`
    # is on the page original_title names.
    assert list(read_english_entries(path)) == [
        entry("dog", "noun", sense("An animal."), sense("dogs", is_form_of=True)),
        entry("colour", "noun", sense("Alternative form of color", is_alt_of=True)),
        entry("x", "noun", sense()),
        WiktionaryEntry(
            "C`num`",
            "name",
            (sense("A programming language."),),
            page_title="Unsupported titles/C`num`",
        ),
    ]


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"lang_code": "en", "pos": "noun", "senses": []}, "without its word"),
        ({"word": "dog", "lang_code": "en", "senses": []}, "without its word"),
        ({"word": "dog", "lang_code": "en", "pos": "noun"}, "without a list of senses"),
        (
            {
                "word": "dog",
                "original_title": ["dog"],
                "lang_code": "en",
                "pos": "noun",
                "senses": [],
            },
            "original_title is not a string",
        ),
        (
            {"word": "dog", "lang_code": "en", "pos": "noun", "senses": [1]},
            "not a JSON",
        ),
        (
            {
                "word": "dog",
                "lang_code": "en",
                "pos": "noun",
                "senses": [{"glosses": "x"}],
            },
            "is not a list",
        ),
        (
            {
                "word": "dog",
                "lang_code": "en",
                "pos": "noun",
                "senses": [{"tags": [1]}],
            },
            "not a string",
        ),
        ([1, 2], "not a JSON object"),
    ],
)
def test_the_reader_stops_at_an_english_entry_it_cannot_read(tmp_path, record, message):
    path = tmp_path / "dump.jsonl.gz"
    write_dump(path, [record])
    with pytest.raises(ValueError, match=message):
        list(read_english_entries(path))
