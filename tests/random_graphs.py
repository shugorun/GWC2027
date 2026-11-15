"""Random graphs in the format of docs/graph_format.md.

The real graphs have about 100,000 nodes and up to about 1,000,000 edges.
Later stages can try their algorithms at that size with these graphs before
the preprocessing has made the real ones, and compare them with brute force
on small ones. Their content means nothing; only their form and their
invariants are tested.
"""

import random

from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node


def make_random_graph(seed, node_count, edge_count):
    """Return a graph of `node_count` nouns and `edge_count` random edges.

    The nodes are named node0, node1, ... with zeros in front, so that their
    names sort in the order of their numbers. Edges are drawn with
    random.Random(seed), never a self-loop and never twice, so the same seed
    always gives the same graph.
    """
    if edge_count > node_count * (node_count - 1):
        message = "more edges than a graph of that size can hold"
        raise ValueError(message)
    generator = random.Random(seed)
    digit_count = len(str(node_count - 1))
    nodes = []
    for number in range(node_count):
        nodes.append(Node(f"node{number:0{digit_count}d}", "n"))
    number_pairs = set()
    while len(number_pairs) < edge_count:
        source_number = generator.randrange(node_count)
        target_number = generator.randrange(node_count)
        if source_number != target_number:
            number_pairs.add((source_number, target_number))
    edges = []
    for source_number, target_number in sorted(number_pairs):
        edges.append(Edge(nodes[source_number], nodes[target_number]))
    return DefinitionGraph(GraphId("pwn", "all", "L1"), tuple(nodes), tuple(edges))
