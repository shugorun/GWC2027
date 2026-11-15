"""Tests for src/defgraph/build_graph/segments.py and selection.py.

Expected values are worked out by hand from the rows written in each test.
The needs_data tests check invariants of the real data: every English row
but one per synset is a segment, every synset of a sense has a segment,
and a synset's Japanese segments have the numbers of its English ones.
"""

from pathlib import Path

import pytest

from defgraph.build_graph.jwn_db import (
    DefinitionRow,
    JwnSense,
    read_definition_rows,
    read_jwn_senses,
)
from defgraph.build_graph.segments import (
    count_lost_segments,
    fix_text,
    leave_out_whole_gloss,
    make_jwn_segments,
    make_pwn_segments,
    make_synset_segments,
)
from defgraph.build_graph.selection import (
    keep_jwn_senses,
    keep_pwn_senses,
    list_nodes,
    list_synsets,
)
from defgraph.build_graph.wndb import PwnSense, read_glosses, read_pwn_senses
from defgraph.graph.types import Node, Segment, Sense

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SYNSET = "00000010-n"


def row(sid, text, order=1, synset=SYNSET):
    return DefinitionRow(synset, sid, text, order)


def names(events):
    return [(event.segment_index, event.name) for event in events]


def test_fix_text_strips_both_ends_and_records_it():
    events = []
    assert fix_text(row(2, " a dog "), events) == "a dog"
    assert names(events) == [(2, "rows stripped")]


def test_fix_text_restores_the_three_entities_and_records_the_row_once():
    events = []
    assert fix_text(row(0, "`Currier &amp; Ives' (`&lt;' or `&gt;')"), events) == (
        "`Currier & Ives' (`<' or `>')"
    )
    assert names(events) == [(0, "rows with entities restored")]


def test_fix_text_leaves_a_clean_row_and_other_entities_alone():
    # The full-width "&amp;" of one JWN row is not an XML entity.
    full_width = "\N{FULLWIDTH AMPERSAND}amp\N{FULLWIDTH SEMICOLON}"
    events = []
    text = f"a dog &nbsp; {full_width}"
    assert fix_text(row(0, text), events) == text
    assert events == []


def test_the_first_equal_row_numbered_zero_is_the_whole_gloss():
    # Both rows equal the gloss (a one-segment gloss): the first is left out.
    rows = [row(0, "a dog", 1), row(0, "a dog ", 2)]
    assert leave_out_whole_gloss(rows, "a dog") == [rows[1]]


def test_the_whole_gloss_row_is_found_wherever_it_stands():
    rows = [row(0, "a dog", 1), row(1, "a pet", 2), row(0, 'a dog; a pet; "x"', 3)]
    assert leave_out_whole_gloss(rows, 'a dog; a pet; "x"') == rows[:2]


def test_a_synset_without_a_whole_gloss_row_is_refused():
    with pytest.raises(ValueError, match="no row numbered 0"):
        leave_out_whole_gloss([row(0, "a dog"), row(1, "a pet")], "a dog; a cat")


def test_a_row_numbered_one_equal_to_the_gloss_is_not_the_whole_gloss():
    with pytest.raises(ValueError, match="no row numbered 0"):
        leave_out_whole_gloss([row(1, "a dog")], "a dog")


def test_synset_segments_are_numbered_by_sid_and_sorted():
    segments = make_synset_segments([row(1, "b"), row(0, "a")], [])
    assert segments == [Segment(SYNSET, 0, "a"), Segment(SYNSET, 1, "b")]


def test_two_rows_with_one_number_are_refused():
    with pytest.raises(ValueError, match="two rows numbered 0"):
        make_synset_segments([row(0, "a"), row(0, "b")], [])


def nine_segments():
    return [Segment(SYNSET, number, f"s{number}") for number in range(9)]


def test_parts_after_the_ninth_segment_are_lost_but_examples_are_not_counted():
    # After "s8": "s9", "s10", then a usage example: two parts are lost,
    # recorded on the ninth segment (number 8).
    gloss = 's0; s1; s2; s3; s4; s5; s6; s7; s8; s9; s10; "an example"'
    events = []
    count_lost_segments(nine_segments(), gloss, events)
    assert names(events) == [
        (8, "synsets cut at nine segments"),
        (8, "segments lost to the nine-row limit"),
        (8, "segments lost to the nine-row limit"),
    ]


def test_a_nine_segment_synset_whose_gloss_ends_there_loses_nothing():
    events = []
    count_lost_segments(
        nine_segments(), 's0; s1; s2; s3; s4; s5; s6; s7; s8; "x"', events
    )
    assert events == []


def test_fewer_than_nine_segments_are_never_cut():
    events = []
    count_lost_segments(
        nine_segments()[:8], "s0; s1; s2; s3; s4; s5; s6; s7; s9", events
    )
    assert events == []


def test_a_ninth_segment_missing_from_the_gloss_is_recorded():
    events = []
    count_lost_segments(nine_segments(), "something else", events)
    assert names(events) == [(8, "nine-segment synsets not found in the gloss")]


def test_pwn_segments_leave_out_the_whole_gloss_and_fix_the_text():
    rows = [
        row(0, 'a dog; a pet; "x"', 1),
        row(0, "a dog", 2),
        row(1, " a pet &amp; more", 3),
    ]
    segments, events = make_pwn_segments(rows, {SYNSET: 'a dog; a pet; "x"'})
    assert segments == (Segment(SYNSET, 0, "a dog"), Segment(SYNSET, 1, "a pet & more"))
    assert names(events) == [(1, "rows stripped"), (1, "rows with entities restored")]


def test_jwn_segments_keep_every_row():
    rows = [row(0, "犬", 1, "00000020-n"), row(0, "イヌ属の一員 ", 2)]
    segments, events = make_jwn_segments(rows)
    assert segments == (
        Segment(SYNSET, 0, "イヌ属の一員"),
        Segment("00000020-n", 0, "犬"),
    )
    assert [(e.synset, e.name) for e in events] == [(SYNSET, "rows stripped")]


PWN_SENSES = (
    PwnSense("dog", "n", "00000010-n", is_first=True),
    PwnSense("dog", "n", "00000020-n", is_first=False),
    PwnSense("cat", "n", "00000030-n", is_first=True),
)
JWN_SENSES = (
    JwnSense("犬", "n", "00000010-n", is_checked=True),
    JwnSense("イヌ", "n", "00000010-n", is_checked=False),
)


def test_pwn_all_keeps_every_sense_sorted():
    assert keep_pwn_senses(PWN_SENSES, "all", set()) == (
        Sense(Node("cat", "n"), "00000030-n"),
        Sense(Node("dog", "n"), "00000010-n"),
        Sense(Node("dog", "n"), "00000020-n"),
    )


def test_pwn_first_keeps_the_first_senses_only():
    assert keep_pwn_senses(PWN_SENSES, "first", set()) == (
        Sense(Node("cat", "n"), "00000030-n"),
        Sense(Node("dog", "n"), "00000010-n"),
    )


def test_pwn_shared_keeps_the_senses_of_jwn_synsets_only():
    assert keep_pwn_senses(PWN_SENSES, "shared", {"00000010-n"}) == (
        Sense(Node("dog", "n"), "00000010-n"),
    )


def test_pwn_has_no_checked_selection():
    with pytest.raises(ValueError, match="PWN has no sense selection"):
        keep_pwn_senses(PWN_SENSES, "checked", set())


def test_jwn_checked_keeps_the_hand_senses_only():
    assert keep_jwn_senses(JWN_SENSES, "checked") == (
        Sense(Node("犬", "n"), "00000010-n"),
    )
    assert len(keep_jwn_senses(JWN_SENSES, "all")) == 2


def test_jwn_has_no_first_selection():
    with pytest.raises(ValueError, match="JWN has no sense selection"):
        keep_jwn_senses(JWN_SENSES, "first")


def test_the_nodes_are_the_headwords_of_the_senses_once_each():
    senses = keep_pwn_senses(PWN_SENSES, "all", set())
    assert list_nodes(senses) == (Node("cat", "n"), Node("dog", "n"))
    assert list_synsets(senses) == {"00000010-n", "00000020-n", "00000030-n"}


@pytest.mark.needs_data
def test_the_real_pwn_segments_are_every_english_row_but_the_whole_gloss():
    database = RAW / "jwn" / "wnjpn.db"
    rows = read_definition_rows(database, "pwn")
    glosses = read_glosses(RAW / "pwn" / "dict")
    segments, _ = make_pwn_segments(rows, glosses)
    assert len(segments) == len(rows) - len(glosses)
    pwn_synsets = {sense.synset for sense in read_pwn_senses(RAW / "pwn" / "dict")}
    assert pwn_synsets <= {segment.synset for segment in segments}


@pytest.mark.needs_data
def test_the_real_jwn_segments_have_the_numbers_of_the_english_ones():
    database = RAW / "jwn" / "wnjpn.db"
    pwn_segments, _ = make_pwn_segments(
        read_definition_rows(database, "pwn"), read_glosses(RAW / "pwn" / "dict")
    )
    jwn_segments, _ = make_jwn_segments(read_definition_rows(database, "jwn"))
    jwn_synsets = {sense.synset for sense in read_jwn_senses(database)}
    pwn_segment_keys = set()
    for segment in pwn_segments:
        if segment.synset in jwn_synsets:
            pwn_segment_keys.add((segment.synset, segment.segment_index))
    jwn_segment_keys = set()
    for segment in jwn_segments:
        if segment.synset in jwn_synsets:
            jwn_segment_keys.add((segment.synset, segment.segment_index))
    assert pwn_segment_keys == jwn_segment_keys
    assert jwn_synsets <= {synset for synset, _ in jwn_segment_keys}
