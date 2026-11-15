"""Tests for src/defgraph/kernel/kernel.py.

The expected Kernels come from hand calculations on the sample graphs
(tests/graph_sample) and on small graphs written below, and from brute
force on small random graphs: a node is in the Kernel when a cycle can be
reached from it (docs/kernel_and_core.md §1).
"""

from pathlib import Path

import pytest

from brute_force import find_kernel_nodes
from defgraph.graph.graph_io import read_graph
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node, parse_graph_path
from defgraph.kernel.kernel import find_kernel, select_part
from random_graphs import make_random_graph

SAMPLE_DIR = Path(__file__).resolve().parent / "graph_sample"
GRAPH_ID = GraphId("jwn", "all", "L0")


def make_graph(lemmas, lemma_pairs):
    """Make a graph of nouns from lemmas in file order and (source, target) pairs."""
    nodes = []
    for lemma in lemmas:
        nodes.append(Node(lemma, "n"))
    edges = []
    for source_lemma, target_lemma in lemma_pairs:
        edges.append(Edge(Node(source_lemma, "n"), Node(target_lemma, "n")))
    return DefinitionGraph(GRAPH_ID, tuple(nodes), tuple(edges))


def test_the_kernel_of_pwn_all_l0_is_the_one_worked_out_by_hand():
    # By hand, from tests/graph_sample/pwn/all/L0/edges.tsv:
    # - On a cycle: animal, thing and move (each pair defines each other),
    #   dog <-> bark (v), and bark (n) <-> tree. They stay.
    # - hot (a) -> dog reaches a cycle, so it stays, though no edge enters it.
    # - domestic_dog, hot_dog, st._bernard and o'clock have no edge out and
    #   go; then sausage (its one edge out goes to hot_dog), then meat (its
    #   one edge out goes to sausage).
    # - The 22 edges lose the 9 that touch a removed node: hot ->
    #   domestic_dog, hot -> hot_dog, animal -> domestic_dog, animal -> meat,
    #   dog -> domestic_dog, dog -> st._bernard, meat -> sausage, sausage ->
    #   hot_dog, bark (v) -> domestic_dog. 13 remain, listed in file order.
    graph = read_graph(SAMPLE_DIR, parse_graph_path("pwn/all/L0"))
    hot, animal = Node("hot", "a"), Node("animal", "n")
    bark_noun, dog = Node("bark", "n"), Node("dog", "n")
    thing, tree = Node("thing", "n"), Node("tree", "n")
    bark_verb, move = Node("bark", "v"), Node("move", "v")

    kernel = find_kernel(graph)

    assert kernel.graph_id == graph.graph_id
    assert kernel.nodes == (hot, animal, bark_noun, dog, thing, tree, bark_verb, move)
    assert kernel.edges == (
        Edge(hot, dog),
        Edge(animal, dog),
        Edge(animal, thing),
        Edge(animal, move),
        Edge(bark_noun, tree),
        Edge(dog, bark_verb),
        Edge(thing, animal),
        Edge(thing, dog),
        Edge(thing, move),
        Edge(tree, bark_noun),
        Edge(bark_verb, dog),
        Edge(move, animal),
        Edge(move, thing),
    )


def test_a_mention_found_only_in_l1_brings_its_chain_into_the_kernel():
    # By hand: pwn/all/L1 reads "hot dog" as hot_dog, giving hot_dog -> dog,
    # so a cycle can be reached from hot_dog, and from sausage -> hot_dog
    # and meat -> sausage too. Only domestic_dog, st._bernard and o'clock,
    # with no edge out, are removed.
    graph = read_graph(SAMPLE_DIR, parse_graph_path("pwn/all/L1"))
    removed_nodes = [
        Node("domestic_dog", "n"),
        Node("st._bernard", "n"),
        Node("o'clock", "r"),
    ]
    expected_nodes = []
    for node in graph.nodes:
        if node not in removed_nodes:
            expected_nodes.append(node)

    assert find_kernel(graph).nodes == tuple(expected_nodes)
    assert len(expected_nodes) == 14 - 3


def test_the_japanese_sample_graphs_differ_in_l0_and_l1_as_worked_out():
    # By hand: in jwn/all/L0, 木 defines only 木の皮 and 樹皮, which define
    # nothing, so all three go; 肉 and イヌ define nothing either. The
    # cycles もの, 動物, 動く and 犬 <-> 吠える stay. In L1, 木の皮 -> 木
    # closes a cycle, so 木 and 木の皮 stay too; 樹皮 still goes.
    l0_kernel = find_kernel(read_graph(SAMPLE_DIR, parse_graph_path("jwn/all/L0")))
    l1_kernel = find_kernel(read_graph(SAMPLE_DIR, parse_graph_path("jwn/all/L1")))
    l0_lemmas = [node.lemma for node in l0_kernel.nodes]
    l1_lemmas = [node.lemma for node in l1_kernel.nodes]
    assert l0_lemmas == ["もの", "動物", "犬", "動く", "吠える"]
    assert l1_lemmas == ["もの", "動物", "木", "木の皮", "犬", "動く", "吠える"]


def test_a_node_stays_when_a_cycle_can_be_reached_from_it_and_goes_otherwise():
    # By hand: a <-> b is a cycle. No edge enters c, but c -> a reaches the
    # cycle, so c stays. d is defined by b but defines nothing, so it goes;
    # e's only edge out goes to d, so e goes after d.
    graph = make_graph(
        ["a", "b", "c", "d", "e"],
        [("a", "b"), ("b", "a"), ("b", "d"), ("c", "a"), ("e", "d")],
    )
    kernel = find_kernel(graph)
    assert kernel == make_graph(["a", "b", "c"], [("a", "b"), ("b", "a"), ("c", "a")])


def test_a_graph_without_a_cycle_has_no_kernel():
    graph = make_graph(["a", "b", "c"], [("a", "b"), ("a", "c"), ("b", "c")])
    with pytest.raises(ValueError, match="no cycle"):
        find_kernel(graph)


def test_the_kernel_is_the_set_of_nodes_found_by_brute_force():
    # Brute force (tests/brute_force.py) walks every path from every node.
    # Graphs of 9 nodes and 3 to 22 edges: some have no cycle at all.
    graph_without_cycle_count = 0
    for seed in range(400):
        graph = make_random_graph(seed, node_count=9, edge_count=3 + seed % 20)
        expected_nodes = find_kernel_nodes(graph)
        if not expected_nodes:
            graph_without_cycle_count += 1
            with pytest.raises(ValueError, match="no cycle"):
                find_kernel(graph)
            continue
        kernel = find_kernel(graph)
        assert set(kernel.nodes) == expected_nodes
        assert kernel == select_part(graph, expected_nodes)
        # The Kernel of a Kernel is itself: every node in it reaches a cycle.
        assert find_kernel(kernel) == kernel
    # Both kinds of graph were met.
    assert 0 < graph_without_cycle_count < 400


def test_select_part_keeps_the_nodes_and_the_edges_between_them_in_file_order():
    # By hand: keeping a, c and d of a -> b, a -> c, c -> d, d -> a keeps
    # the edges a -> c, c -> d and d -> a, in the order of the graph.
    graph = make_graph(
        ["a", "b", "c", "d"], [("a", "b"), ("a", "c"), ("c", "d"), ("d", "a")]
    )
    kept_nodes = {Node("d", "n"), Node("a", "n"), Node("c", "n")}
    assert select_part(graph, kept_nodes) == make_graph(
        ["a", "c", "d"], [("a", "c"), ("c", "d"), ("d", "a")]
    )


def test_select_part_refuses_a_node_of_another_graph_and_a_part_without_edges():
    graph = make_graph(["a", "b", "c"], [("a", "b"), ("b", "a"), ("b", "c")])
    with pytest.raises(ValueError, match="not a node of the graph"):
        select_part(graph, {Node("a", "n"), Node("x", "n")})
    with pytest.raises(ValueError, match="no node or no edge"):
        select_part(graph, {Node("a", "n"), Node("c", "n")})
