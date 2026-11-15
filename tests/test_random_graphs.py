"""Tests for tests/random_graphs.py: the graphs are valid and repeatable."""

import pytest

from defgraph.graph.rules import index_graph
from random_graphs import make_random_graph


def test_a_random_graph_has_the_size_asked_and_no_self_loop():
    graph = make_random_graph(seed=1, node_count=2000, edge_count=10000)
    assert len(graph.nodes) == 2000
    assert len(graph.edges) == 10000
    # DefinitionGraph has already refused self-loops, repeats and disorder;
    # every edge appears once among the neighbors.
    indexed = index_graph(graph)
    assert sum(len(numbers) for numbers in indexed.out_neighbors) == 10000


def test_the_same_seed_gives_the_same_graph_and_another_seed_another():
    first = make_random_graph(seed=7, node_count=300, edge_count=900)
    again = make_random_graph(seed=7, node_count=300, edge_count=900)
    other = make_random_graph(seed=8, node_count=300, edge_count=900)
    assert first == again
    assert first.edges != other.edges


def test_a_graph_cannot_ask_for_more_edges_than_it_can_hold():
    # 3 nodes hold at most 3 * 2 = 6 edges without self-loops.
    assert len(make_random_graph(seed=0, node_count=3, edge_count=6).edges) == 6
    with pytest.raises(ValueError, match="more edges"):
        make_random_graph(seed=0, node_count=3, edge_count=7)
