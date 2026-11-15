"""Tests for src/defgraph/build_graph/graphs.py.

Three synsets, written by hand:

| synset | headword | segment | mentions |
|---|---|---|---|
| 00000001-n | dog | an animal or cat | animal, cat |
| 00000002-n | animal | a dog | dog |
| 00000003-n | cat | a dog | dog |

The smaller graph keeps the senses of dog and animal. Expected values are
counted by hand in each test.
"""

import pytest

from defgraph.build_graph.events import NO_HEADWORD, TOKEN_MENTION, Event
from defgraph.build_graph.graphs import (
    DROPPED_MENTIONS,
    count_dropped_mentions,
    count_graph,
    make_graph_parts,
)
from defgraph.graph.types import GraphId, Mention, Node, Segment, Sense

DOG = Node("dog", "n")
ANIMAL = Node("animal", "n")
CAT = Node("cat", "n")
SEGMENTS = (
    Segment("00000001-n", 0, "an animal or cat"),
    Segment("00000002-n", 0, "a dog"),
    Segment("00000003-n", 0, "a dog"),
)
ALL_MENTIONS = (
    Mention("00000001-n", 0, 3, 9, "animal", ANIMAL),
    Mention("00000001-n", 0, 13, 16, "cat", CAT),
    Mention("00000002-n", 0, 2, 5, "dog", DOG),
    Mention("00000003-n", 0, 2, 5, "dog", DOG),
)
SMALLER_SENSES = (Sense(ANIMAL, "00000002-n"), Sense(DOG, "00000001-n"))


def make_smaller_graph():
    graph_id = GraphId("pwn", "shared", "L0")
    return make_graph_parts(graph_id, SMALLER_SENSES, SEGMENTS, ALL_MENTIONS)


def test_only_the_mentions_in_the_graphs_segments_count_as_dropped():
    # In the kept segments (dog's and animal's): animal, cat, dog = 3; the
    # graph keeps animal and dog = 2, so 1 is dropped (cat). The dog in
    # cat's segment is outside the graph, not dropped: counting it would
    # give 2.
    parts = make_smaller_graph()
    assert len(parts.mentions) == 2
    assert count_dropped_mentions(ALL_MENTIONS, parts) == 1


def test_a_graph_counts_the_events_of_its_own_segments_and_mentions():
    events = [
        Event("00000001-n", 0, TOKEN_MENTION, "animal", "animal", "n"),
        Event("00000001-n", 0, TOKEN_MENTION, "cat", "cat", "n"),
        Event("00000002-n", 0, TOKEN_MENTION, "dog", "dog", "n"),
        Event("00000003-n", 0, TOKEN_MENTION, "dog", "dog", "n"),
        Event("00000003-n", 0, NO_HEADWORD, "a", "", "DET"),
    ]
    graph_counts = count_graph(make_smaller_graph(), events, ALL_MENTIONS)
    # animal and dog in kept segments; cat is no node; cat's segment is not
    # the graph's, so its mention and its unmatched token do not count.
    assert graph_counts.counts[TOKEN_MENTION] == 2
    assert graph_counts.counts[NO_HEADWORD] == 0
    assert NO_HEADWORD in graph_counts.counts
    assert graph_counts.counts[DROPPED_MENTIONS] == 1
    assert graph_counts.unmatched == {}


def test_an_event_name_no_list_holds_is_refused():
    events = [Event("00000001-n", 0, "made-up counter")]
    with pytest.raises(ValueError, match="no list holds"):
        count_graph(make_smaller_graph(), events, ALL_MENTIONS)
