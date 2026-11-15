"""Tests for src/defgraph/grounding/covered_edges.py.

The expected covered edges come from hand calculations on small graphs
written below. That removing them changes no grounding set is checked by
brute force on small random graphs: every set of nodes is tried on the
graph and on the graph without its covered edges.
"""

from brute_force import find_grounding_node_sets
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node
from defgraph.grounding.covered_edges import (
    find_components_without_covered_edges,
    find_covered_edges,
    remove_covered_edges,
)
from random_graphs import make_random_graph

GRAPH_ID = GraphId("jwn", "all", "L1")


def make_graph(lemmas, lemma_pairs):
    """Make a graph of nouns from lemmas in file order and (source, target) pairs."""
    nodes = []
    for lemma in lemmas:
        nodes.append(Node(lemma, "n"))
    edges = []
    for source_lemma, target_lemma in lemma_pairs:
        edges.append(Edge(Node(source_lemma, "n"), Node(target_lemma, "n")))
    return DefinitionGraph(GRAPH_ID, tuple(nodes), tuple(edges))


def list_lemma_pairs(edges):
    """Return each edge as a (source lemma, target lemma) pair."""
    return [(edge.source.lemma, edge.target.lemma) for edge in edges]


def test_edges_whose_cycles_all_pass_a_mutual_pair_are_covered():
    # a and b form a mutual pair. Setting aside its two edges leaves
    # b -> c -> d -> a, a path without a cycle, so all three are covered.
    graph = make_graph(
        ["a", "b", "c", "d"],
        [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "a")],
    )
    assert list_lemma_pairs(find_covered_edges(graph)) == [
        ("b", "c"),
        ("c", "d"),
        ("d", "a"),
    ]


def test_edges_on_a_cycle_without_mutual_pairs_are_not_covered():
    # The graph above with d -> b added. Setting aside the mutual pair
    # leaves the cycle b -> c -> d -> b, so its edges are not covered. The
    # only edge out of a is a -> b, an edge of the mutual pair, so d -> a
    # still lies on no cycle and is covered.
    graph = make_graph(
        ["a", "b", "c", "d"],
        [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "a"), ("d", "b")],
    )
    assert list_lemma_pairs(find_covered_edges(graph)) == [("d", "a")]


def test_the_edges_of_a_mutual_pair_are_never_covered():
    graph = make_graph(["a", "b"], [("a", "b"), ("b", "a")])
    assert find_covered_edges(graph) == ()


def test_an_edge_between_two_components_is_not_counted():
    # b -> c lies on no cycle at all: a, b and c, d are two components.
    graph = make_graph(
        ["a", "b", "c", "d"],
        [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "c")],
    )
    assert find_covered_edges(graph) == ()


def test_removing_covered_edges_keeps_the_nodes_and_the_other_edges():
    graph = make_graph(
        ["a", "b", "c", "d"],
        [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "a")],
    )
    reduced_graph = remove_covered_edges(graph)
    assert reduced_graph.nodes == graph.nodes
    assert list_lemma_pairs(reduced_graph.edges) == [("a", "b"), ("b", "a")]


def test_removing_covered_edges_can_split_a_component():
    # a -> b -> c -> d -> a is one component of two mutual pairs (a, b and
    # c, d). Its other edges, b -> c and d -> a, lie on no cycle without
    # the mutual pairs, so the component splits into a, b and c, d. Both
    # have two nodes, so the one holding a, which comes first, is first.
    graph = make_graph(
        ["a", "b", "c", "d"],
        [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "a"), ("d", "c")],
    )
    components = find_components_without_covered_edges(graph)
    lemmas_by_component = []
    for component in components:
        lemmas_by_component.append([node.lemma for node in component.nodes])
    assert lemmas_by_component == [["a", "b"], ["c", "d"]]
    assert list_lemma_pairs(components[1].edges) == [("c", "d"), ("d", "c")]


def test_a_graph_without_a_cycle_has_no_component():
    graph = make_graph(["a", "b"], [("a", "b")])
    assert find_covered_edges(graph) == ()
    assert find_components_without_covered_edges(graph) == ()


def test_removing_covered_edges_changes_no_grounding_set_on_random_graphs():
    covered_edge_count = 0
    for seed in range(300):
        node_count = 4 + seed % 4
        graph = make_random_graph(seed, node_count, 2 * node_count)
        reduced_graph = remove_covered_edges(graph)
        covered_edge_count += len(graph.edges) - len(reduced_graph.edges)
        assert find_grounding_node_sets(reduced_graph) == find_grounding_node_sets(
            graph
        ), f"seed {seed}"
    # The test means something only if covered edges were met.
    assert covered_edge_count > 100
