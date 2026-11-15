"""Tests for src/defgraph/graph/rules.py.

The edges of the sample graphs were written by hand (tests/graph_sample),
so find_edges is checked against them; the self-references against the
README; the selections against the sample files of each selection; and
index_graph against a graph worked out below.
"""

from pathlib import Path

import pytest

from defgraph.graph.graph_io import read_graph_parts
from defgraph.graph.rules import (
    find_edges,
    find_self_reference_mentions,
    index_graph,
    select_mentions,
    select_segments,
)
from defgraph.graph.types import (
    ALL_GRAPH_IDS,
    DefinitionGraph,
    Edge,
    GraphId,
    Mention,
    Node,
    Sense,
    format_graph_path,
    parse_graph_path,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "graph_sample"

# From the README: the headword and synset of every self-reference.
README_SELF_REFERENCES = {
    "jwn/all/L0": [("もの", "00000010-n"), ("木", "00000080-n"), ("肉", "00000090-n")],
    "jwn/all/L1": [("もの", "00000010-n"), ("肉", "00000090-n")],
    "jwn/checked/L0": [("もの", "00000010-n"), ("木", "00000080-n")],
    "jwn/checked/L1": [("もの", "00000010-n")],
    "pwn/all/L0": [("dog", "00000040-n"), ("tree", "00000080-n")],
    "pwn/all/L1": [("tree", "00000080-n")],
    "pwn/first/L0": [("dog", "00000040-n"), ("tree", "00000080-n")],
    "pwn/first/L1": [("tree", "00000080-n")],
    "pwn/shared/L0": [("dog", "00000040-n"), ("tree", "00000080-n")],
    "pwn/shared/L1": [("tree", "00000080-n")],
    "wkt/all/L0": [("dog", "00000004-n")],
    "wkt/all/L1": [],
    "wkt/pwn_all/L0": [("dog", "00000004-n")],
    "wkt/pwn_all/L1": [],
    "wkt/pwn_shared/L0": [("dog", "00000004-n")],
    "wkt/pwn_shared/L1": [],
}


def test_the_formula_gives_the_hand_written_edges_of_every_sample_graph():
    for graph_id in ALL_GRAPH_IDS:
        parts = read_graph_parts(SAMPLE_DIR, graph_id)
        assert find_edges(parts.senses, parts.mentions) == parts.graph.edges


def test_a_mention_makes_an_edge_to_every_other_headword_of_its_synset():
    # By hand: 00000040-n has dog and domestic_dog; "animal" in its
    # definition gives animal -> dog and animal -> domestic_dog, and "dog"
    # in it gives dog -> domestic_dog only, never dog -> dog.
    dog = Node("dog", "n")
    domestic_dog = Node("domestic_dog", "n")
    animal = Node("animal", "n")
    senses = [Sense(dog, "00000040-n"), Sense(domestic_dog, "00000040-n")]
    mentions = [
        Mention("00000040-n", 0, 3, 9, "animal", animal),
        Mention("00000040-n", 2, 10, 13, "dog", dog),
    ]
    assert find_edges(senses, mentions) == (
        Edge(animal, dog),
        Edge(animal, domestic_dog),
        Edge(dog, domestic_dog),
    )


def test_a_mention_in_a_synset_without_senses_stops_the_formula():
    dog = Node("dog", "n")
    mention = Mention("00000099-n", 0, 0, 3, "dog", dog)
    with pytest.raises(ValueError, match="which no sense has"):
        find_edges([Sense(dog, "00000040-n")], [mention])
    with pytest.raises(ValueError, match="which no sense has"):
        find_self_reference_mentions([Sense(dog, "00000040-n")], [mention])


def test_the_self_references_of_every_sample_graph_are_those_of_the_readme():
    for graph_id in ALL_GRAPH_IDS:
        parts = read_graph_parts(SAMPLE_DIR, graph_id)
        self_references = find_self_reference_mentions(parts.senses, parts.mentions)
        lemma_synset_pairs = []
        for mention in self_references:
            lemma_synset_pairs.append((mention.node.lemma, mention.synset))
        expected_pairs = README_SELF_REFERENCES[format_graph_path(graph_id)]
        assert lemma_synset_pairs == expected_pairs


def test_the_selections_take_their_segments_and_mentions_from_the_all_graph():
    for graph_id in ALL_GRAPH_IDS:
        if graph_id.sense_selection == "all":
            continue
        all_id = GraphId(graph_id.dictionary, "all", graph_id.multi_token_matching)
        all_parts = read_graph_parts(SAMPLE_DIR, all_id)
        parts = read_graph_parts(SAMPLE_DIR, graph_id)
        assert select_segments(all_parts.segments, parts.senses) == parts.segments
        assert select_mentions(all_parts.mentions, parts.senses) == parts.mentions


def test_a_selection_drops_a_mention_of_a_dropped_headword():
    # By hand: jwn/checked keeps 木 but not 木の皮, so in L1 the mention of
    # 木の皮 in 00000080-n goes, and the segment stays without a mention.
    all_parts = read_graph_parts(SAMPLE_DIR, parse_graph_path("jwn/all/L1"))
    checked = read_graph_parts(SAMPLE_DIR, parse_graph_path("jwn/checked/L1"))
    kept_mentions = select_mentions(all_parts.mentions, checked.senses)
    assert "木の皮" in [mention.surface for mention in all_parts.mentions]
    assert "木の皮" not in [mention.surface for mention in kept_mentions]
    segments = select_segments(all_parts.segments, checked.senses)
    assert "00000080-n" in [segment.synset for segment in segments]


def test_index_graph_numbers_nodes_in_file_order_and_lists_neighbors():
    # By hand: nodes a, b, c (all nouns, in this order); edges a->b, a->c,
    # c->a. Out of a: b, c (1, 2); out of c: a (0). Into a: c (2); into b
    # and c: a (0).
    a, b, c = Node("a", "n"), Node("b", "n"), Node("c", "n")
    graph = DefinitionGraph(
        GraphId("jwn", "all", "L0"), (a, b, c), (Edge(a, b), Edge(a, c), Edge(c, a))
    )
    indexed = index_graph(graph)
    assert indexed.nodes == (a, b, c)
    assert indexed.out_neighbors == ((1, 2), (), (0,))
    assert indexed.in_neighbors == ((2,), (0,), (0,))


def test_index_graph_keeps_every_edge_of_a_sample_graph():
    parts = read_graph_parts(SAMPLE_DIR, parse_graph_path("pwn/all/L0"))
    indexed = index_graph(parts.graph)
    # 22 edges in the README; each appears once out and once in.
    assert sum(len(numbers) for numbers in indexed.out_neighbors) == 22
    assert sum(len(numbers) for numbers in indexed.in_neighbors) == 22
    # o'clock has no edge at all (README: a node without edges).
    clock_node = indexed.nodes.index(Node("o'clock", "r"))
    assert indexed.out_neighbors[clock_node] == ()
    assert indexed.in_neighbors[clock_node] == ()
