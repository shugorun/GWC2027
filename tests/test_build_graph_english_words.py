"""Tests for the English word handling of src/defgraph/build_graph/analysis.py.

The Stanza words and tokens are stand-ins written by hand
(SimpleNamespace objects with the attributes the code reads), so no model
runs. Expected offsets, heads and events are worked out by hand from the
rules of docs/preprocessing.md §3, as each comment shows.
"""

from types import SimpleNamespace

import pytest

from defgraph.build_graph.analysis import (
    _find_word_offsets,
    _read_language_tag,
    _read_lemma,
    _remove_verb_hint,
)
from defgraph.build_graph.events import (
    MISSING_LANGUAGE_TAGS,
    MISSING_LEMMAS,
    MULTI_WORD_TOKEN_SPLITS,
    TOKENS_ATTACHED_TO_HINT,
    VERB_HINTS,
)
from defgraph.graph.types import Segment

SEGMENT = Segment("00000010-v", 0, "make up a story")


def stanza_word(text, upos, xpos, start=None):
    end = None if start is None else start + len(text)
    return SimpleNamespace(
        text=text, upos=upos, xpos=xpos, start_char=start, end_char=end
    )


def stanza_token(text, start, words):
    return SimpleNamespace(text=text, start_char=start, words=words)


def names(events):
    return [event.name for event in events]


def test_offsets_that_stanza_gives_are_kept_and_not_counted():
    words = [
        stanza_word("someone", "PRON", "NN", 10),
        stanza_word("'s", "PART", "POS", 17),
    ]
    events = []
    offsets, is_split = _find_word_offsets(
        stanza_token("someone's", 10, words), SEGMENT, events
    )
    assert offsets == [(10, 17), (17, 19)]
    assert is_split is False
    assert events == []


def test_a_token_without_word_offsets_is_cut_into_its_words_and_counted():
    # someone's at 10: someone is 7 characters (10-17), 's is 2 (17-19).
    words = [stanza_word("someone", "PRON", "NN"), stanza_word("'s", "PART", "POS")]
    events = []
    offsets, is_split = _find_word_offsets(
        stanza_token("someone's", 10, words), SEGMENT, events
    )
    assert offsets == [(10, 17), (17, 19)]
    assert is_split is True
    assert names(events) == [MULTI_WORD_TOKEN_SPLITS] * 2


def test_a_split_token_with_two_content_words_is_refused():
    # A pronoun tagged NN (someone) is a content word like a noun.
    for first in [stanza_word("dog", "NOUN", "NN"), stanza_word("some", "PRON", "NN")]:
        words = [first, stanza_word("body", "NOUN", "NN")]
        token = stanza_token(first.text + "body", 0, words)
        with pytest.raises(ValueError, match="two content words"):
            _find_word_offsets(token, SEGMENT, [])


def test_a_split_token_whose_words_do_not_spell_it_is_refused():
    words = [stanza_word("will", "AUX", "MD"), stanza_word("not", "PART", "RB")]
    with pytest.raises(ValueError, match="do not make up its text"):
        _find_word_offsets(stanza_token("won't", 0, words), SEGMENT, [])


def word(text, start, head, relation):
    return {
        "start": start,
        "end": start + len(text),
        "text": text,
        "lemma": text,
        "upos": "X",
        "xpos": "X",
        "head": head,
        "relation": relation,
        "is_split": False,
    }


def test_the_hint_is_removed_and_offsets_and_heads_move_back():
    # "to make up a story": to(0-2, head make), make(3-7, root),
    # up(8-10, head to: fixed), a(11-12, head story), story(13-18, head make).
    words = [
        word("to", 0, 1, "mark"),
        word("make", 3, None, "root"),
        word("up", 8, 0, "fixed"),
        word("a", 11, 4, "det"),
        word("story", 13, 1, "obj"),
    ]
    events = []
    kept = _remove_verb_hint(SEGMENT, words, events)
    # Offsets shift back by 3; positions by 1. up was attached to the hint,
    # so it takes the hint's head (make, now 0) and relation (mark).
    assert [(w["text"], w["start"], w["head"], w["relation"]) for w in kept] == [
        ("make", 0, None, "root"),
        ("up", 5, 0, "mark"),
        ("a", 8, 3, "det"),
        ("story", 10, 0, "obj"),
    ]
    assert names(events) == [VERB_HINTS, TOKENS_ATTACHED_TO_HINT]


def test_a_word_attached_to_a_root_hint_becomes_a_root():
    words = [word("to", 0, None, "root"), word("stop", 3, 0, "xcomp")]
    kept = _remove_verb_hint(SEGMENT, words, [])
    assert (kept[0]["head"], kept[0]["relation"]) == (None, "root")


def test_a_misaligned_hint_stops_the_run():
    # The first word is not "to" at 0-2, or a word starts inside the hint.
    for words in [
        [word("go", 0, None, "root"), word("make", 3, 0, "xcomp")],
        [word("to", 0, 1, "mark"), word("make", 2, None, "root")],
    ]:
        with pytest.raises(ValueError, match="misaligned"):
            _remove_verb_hint(SEGMENT, words, [])


def test_a_word_without_a_lemma_takes_its_text_and_is_counted():
    events = []
    assert (
        _read_lemma(SimpleNamespace(lemma="dog", text="dogs"), SEGMENT, events) == "dog"
    )
    assert events == []
    assert (
        _read_lemma(SimpleNamespace(lemma=None, text="dogs"), SEGMENT, events) == "dogs"
    )
    assert names(events) == [MISSING_LEMMAS]


def test_a_word_without_a_language_specific_tag_gets_none_and_is_counted():
    events = []
    assert _read_language_tag(SimpleNamespace(xpos="NN"), SEGMENT, events) == "NN"
    assert events == []
    assert _read_language_tag(SimpleNamespace(xpos=None), SEGMENT, events) == ""
    assert names(events) == [MISSING_LANGUAGE_TAGS]
