"""Covered edges and the components found again.

Nothing here reads or writes a file. A covered edge lies inside a
component, is not one of the two edges of a mutual pair, and lies on no
cycle once the edges of mutual pairs are set aside. Every cycle through it
passes both nodes of a mutual pair, and every grounding set holds one of
those two nodes, so removing the edge changes no grounding set (the PIE
rule of Lin and Jou 2000). Removing covered edges can split a component,
so the components are found again afterwards.
"""

from __future__ import annotations

import networkx as nx

from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, Edge, IndexedGraph
from defgraph.kernel.checks import check_components
from defgraph.kernel.components import find_components


def find_covered_edges(graph: DefinitionGraph) -> tuple[Edge, ...]:
    """Find the covered edges of a graph.

    Parameters
    ----------
    graph
        A definition graph. An edge's source is used to define its target.

    Returns
    -------
    tuple[Edge, ...]
        The edges inside a component with a cycle that are not one of the
        two edges of a mutual pair and that join two different strongly
        connected components once the edges of mutual pairs are set aside,
        in the order of edges.tsv. Edges between two components lie on no
        cycle at all and are not counted.
    """
    indexed = index_graph(graph)
    component_numbers = _number_components(graph)
    numbers_without_pairs = _number_components_without_mutual_pairs(indexed)
    number_by_node = {}
    for number, node in enumerate(graph.nodes):
        number_by_node[node] = number

    covered_edges = []
    for edge in graph.edges:
        source_number = number_by_node[edge.source]
        target_number = number_by_node[edge.target]
        source_component = component_numbers[source_number]
        if source_component < 0 or component_numbers[target_number] != source_component:
            continue
        if _is_mutual_pair_edge(indexed, source_number, target_number):
            continue
        if numbers_without_pairs[source_number] != numbers_without_pairs[target_number]:
            covered_edges.append(edge)
    return tuple(covered_edges)


def remove_covered_edges(graph: DefinitionGraph) -> DefinitionGraph:
    """Remove the covered edges of a graph.

    Parameters
    ----------
    graph
        A definition graph.

    Returns
    -------
    DefinitionGraph
        The graph's nodes, and its edges except the covered ones, in file
        order, with the graph's GraphId. Its grounding sets are those of
        the graph.
    """
    covered_edges = set(find_covered_edges(graph))
    uncovered_edges = []
    for edge in graph.edges:
        if edge not in covered_edges:
            uncovered_edges.append(edge)
    return DefinitionGraph(graph.graph_id, graph.nodes, tuple(uncovered_edges))


def find_components_without_covered_edges(
    graph: DefinitionGraph,
) -> tuple[DefinitionGraph, ...]:
    """Find the components with a cycle once the covered edges are removed.

    The answer is checked with check_components before it is returned.

    Parameters
    ----------
    graph
        A definition graph.

    Returns
    -------
    tuple[DefinitionGraph, ...]
        The components of two or more nodes of the graph without its
        covered edges, numbered as in docs/kernel_and_core.md §2: largest
        first, and of two of the same size, the one holding the node that
        comes first in nodes.tsv first. Each holds its nodes and the edges
        between them that are not covered, in file order. Their nodes are
        the cycle nodes of the graph. The tuple is empty when the graph has
        no cycle.
    """
    graph_without_covered_edges = remove_covered_edges(graph)
    components = find_components(graph_without_covered_edges)
    check_components(graph_without_covered_edges, components)
    return components


def _number_components(graph: DefinitionGraph) -> list[int]:
    """Return, for every node number, its component with a cycle, or -1 if none."""
    number_by_node = {}
    for number, node in enumerate(graph.nodes):
        number_by_node[node] = number
    component_numbers = [-1] * len(graph.nodes)
    for component_number, component in enumerate(find_components(graph)):
        for node in component.nodes:
            component_numbers[number_by_node[node]] = component_number
    return component_numbers


def _number_components_without_mutual_pairs(indexed: IndexedGraph) -> list[int]:
    """Give each node its component number once mutual pairs are set aside.

    Every node gets a number, also a node alone, so that two nodes have the
    same number exactly when each can reach the other without using an
    edge of a mutual pair.
    """
    number_graph: nx.DiGraph[int] = nx.DiGraph()
    number_graph.add_nodes_from(range(len(indexed.nodes)))
    for source_number, target_numbers in enumerate(indexed.out_neighbors):
        for target_number in target_numbers:
            if not _is_mutual_pair_edge(indexed, source_number, target_number):
                number_graph.add_edge(source_number, target_number)
    component_numbers = [0] * len(indexed.nodes)
    found_components = nx.strongly_connected_components(number_graph)
    for component_number, numbers in enumerate(found_components):
        for number in numbers:
            component_numbers[number] = component_number
    return component_numbers


def _is_mutual_pair_edge(
    indexed: IndexedGraph, source_number: int, target_number: int
) -> bool:
    """Tell whether the edge from source to target has an edge back."""
    return source_number in indexed.out_neighbors[target_number]
