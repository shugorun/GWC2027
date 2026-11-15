"""Tests for src/defgraph/build_graph/events.py.

The expected counts are counted by hand from the events listed in each
test.
"""

from collections import Counter

from defgraph.build_graph.events import (
    ENGLISH_NAMES,
    JAPANESE_NAMES,
    NINE_ROW_NAMES,
    SHARED_NAMES,
    WIKTIONARY_NAMES,
    Event,
    count_event_details,
    count_events,
    list_event_names,
)

EVENTS = (
    Event("00000010-n", 0, "verb hints"),
    Event("00000010-n", 0, "fallbacks", "dogs", "dog", "n"),
    Event("00000010-n", 1, "fallbacks", "dogs", "dog", "n"),
    Event("00000020-n", 0, "fallbacks", "cats", "cat", "n"),
)


def test_only_the_events_of_the_given_segments_are_counted():
    # Segments (10, 0) and (20, 0): one verb hint, two fallbacks.
    segment_keys = {("00000010-n", 0), ("00000020-n", 0)}
    assert count_events(EVENTS, segment_keys) == Counter(
        {"verb hints": 1, "fallbacks": 2}
    )


def test_no_segment_counts_nothing():
    assert count_events(EVENTS, set()) == Counter()


def test_details_are_counted_for_the_given_names_only():
    # Segments (10, 0) and (10, 1): the two "dogs" fallbacks; the verb hint
    # is another name, and "cats" is in another segment.
    segment_keys = {("00000010-n", 0), ("00000010-n", 1)}
    assert count_event_details(EVENTS, segment_keys, {"fallbacks"}) == Counter(
        {("fallbacks", "dogs", "dog", "n"): 2}
    )


def test_wiktionary_has_the_english_events_but_not_the_nine_row_ones():
    # By hand from events.py: the shared names, then the English ones; only
    # PWN adds the three events of the nine-row synsets of wnjpn.db, and only
    # Wiktionary the lemmas that tokens.tsv cannot hold.
    english = sorted([*SHARED_NAMES, *ENGLISH_NAMES])
    assert list(list_event_names("wkt")) == sorted([*english, *WIKTIONARY_NAMES])
    assert list(list_event_names("pwn")) == sorted([*english, *NINE_ROW_NAMES])
    for name in NINE_ROW_NAMES:
        assert name not in list_event_names("wkt")
    assert list(list_event_names("jwn")) == sorted([*SHARED_NAMES, *JAPANESE_NAMES])
