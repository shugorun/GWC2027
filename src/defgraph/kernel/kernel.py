"""The Kernel of a definition graph (docs/kernel_and_core.md §1).

Nothing here reads or writes a file. The Kernel keeps the nodes from which
a cycle can be reached: a node used to define no remaining node is removed,
which can leave the nodes used to define it with no edge out in turn, and
so on until every remaining node has an edge out to another one.
"""

from __future__ import annotations

from defgraph.graph.rules import index_graph
from defgraph.graph.types import (
    DefinitionGraph,
    IndexedGraph,
    Node,
    format_graph_path,
)


def find_kernel(graph: DefinitionGraph) -> DefinitionGraph:
    """Remove, again and again, every node that has no edge out.

    Parameters
    ----------
    graph
        A definition graph. An edge's source is used to define its target.

    Returns
    -------
    DefinitionGraph
        The Kernel: the nodes from which a cycle can be reached, with the
        edges between them, in file order and with the graph's GraphId.

    Raises
    ------
    ValueError
        If the graph has no cycle, so that no node remains.
    """
    indexed = index_graph(graph)
    is_kept = _mark_kernel_numbers(indexed)
    kernel_nodes = set()
    for number, node in enumerate(indexed.nodes):
        if is_kept[number]:
            kernel_nodes.add(node)
    if not kernel_nodes:
        graph_path = format_graph_path(graph.graph_id)
        message = f"{graph_path}: no cycle, so the Kernel is empty"
        raise ValueError(message)
    return select_part(graph, kernel_nodes)


def _mark_kernel_numbers(indexed: IndexedGraph) -> list[bool]:
    """Return, for every node number, whether the node stays in the Kernel."""
    # For each node, how many of its edges out still lead to a node that
    # has not been removed.
    remaining_out_counts = []
    for out_numbers in indexed.out_neighbors:
        remaining_out_counts.append(len(out_numbers))
    numbers_to_remove = []
    for number, out_count in enumerate(remaining_out_counts):
        if out_count == 0:
            numbers_to_remove.append(number)

    # A node is put on the list once: when it has no edge out at the start,
    # or when its last remaining edge out is lost.
    is_kept = [True] * len(indexed.nodes)
    while numbers_to_remove:
        number = numbers_to_remove.pop()
        is_kept[number] = False
        for source_number in indexed.in_neighbors[number]:
            remaining_out_counts[source_number] -= 1
            if remaining_out_counts[source_number] == 0:
                numbers_to_remove.append(source_number)
    return is_kept


def select_part(graph: DefinitionGraph, kept_nodes: set[Node]) -> DefinitionGraph:
    """Keep some nodes of a graph and the edges between them.

    Parameters
    ----------
    graph
        A definition graph.
    kept_nodes
        The nodes to keep, each a node of the graph.

    Returns
    -------
    DefinitionGraph
        The kept nodes, and every edge of the graph whose source and target
        are both kept, in file order and with the graph's GraphId.

    Raises
    ------
    ValueError
        If a node to keep is not a node of the graph, or if no edge joins
        two kept nodes (a part of a graph needs a node and an edge).
    """
    part_nodes = []
    for node in graph.nodes:
        if node in kept_nodes:
            part_nodes.append(node)
    if len(part_nodes) != len(kept_nodes):
        graph_path = format_graph_path(graph.graph_id)
        message = f"{graph_path}: a node to keep is not a node of the graph"
        raise ValueError(message)
    part_edges = []
    for edge in graph.edges:
        if edge.source in kept_nodes and edge.target in kept_nodes:
            part_edges.append(edge)
    return DefinitionGraph(graph.graph_id, tuple(part_nodes), tuple(part_edges))
