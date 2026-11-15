"""The components with a cycle and the Core (docs/kernel_and_core.md §1 to §3).

Nothing here reads or writes a file. NetworkX finds the strongly connected
components; this module keeps those of two or more nodes, which are the
ones that hold a cycle, numbers them as §2 says, and gives each its edges.
"""

from __future__ import annotations

import networkx as nx

from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, Edge, IndexedGraph, Node


def find_components(graph: DefinitionGraph) -> tuple[DefinitionGraph, ...]:
    """Find the strongly connected components that hold a cycle.

    Parameters
    ----------
    graph
        A definition graph. An edge's source is used to define its target.

    Returns
    -------
    tuple[DefinitionGraph, ...]
        The components of two or more nodes, numbered from 0: largest
        first, and of two of the same size, the one holding the node that
        comes first in nodes.tsv first. Each holds its nodes and the edges
        between them, in file order, with the graph's GraphId. The tuple is
        empty when the graph has no cycle.
    """
    indexed = index_graph(graph)
    numbers_by_component = _find_components_with_a_cycle(indexed)
    numbers_by_component.sort(key=_get_component_order_key)
    return _make_component_graphs(graph, numbers_by_component)


def _find_components_with_a_cycle(indexed: IndexedGraph) -> list[list[int]]:
    """Return the node numbers of each component of two or more nodes, sorted."""
    number_graph: nx.DiGraph[int] = nx.DiGraph()
    number_graph.add_nodes_from(range(len(indexed.nodes)))
    for source_number, target_numbers in enumerate(indexed.out_neighbors):
        for target_number in target_numbers:
            number_graph.add_edge(source_number, target_number)
    numbers_by_component = []
    for component_numbers in nx.strongly_connected_components(number_graph):
        # One node alone holds no cycle, since no graph has a self-loop.
        if len(component_numbers) > 1:
            numbers_by_component.append(sorted(component_numbers))
    return numbers_by_component


def _get_component_order_key(component_numbers: list[int]) -> tuple[int, int]:
    """Order components largest first, then by their first node in nodes.tsv."""
    return (-len(component_numbers), component_numbers[0])


def _make_component_graphs(
    graph: DefinitionGraph, numbers_by_component: list[list[int]]
) -> tuple[DefinitionGraph, ...]:
    """Make each component a DefinitionGraph, walking the edges only once."""
    component_by_node: dict[Node, int] = {}
    for component, component_numbers in enumerate(numbers_by_component):
        for number in component_numbers:
            component_by_node[graph.nodes[number]] = component

    edges_by_component: list[list[Edge]] = []
    for _ in numbers_by_component:
        edges_by_component.append([])
    for edge in graph.edges:
        source_component = component_by_node.get(edge.source)
        if source_component is None:
            continue
        if component_by_node.get(edge.target) == source_component:
            edges_by_component[source_component].append(edge)

    components = []
    for component, component_numbers in enumerate(numbers_by_component):
        component_nodes = []
        for number in component_numbers:
            component_nodes.append(graph.nodes[number])
        component_edges = tuple(edges_by_component[component])
        components.append(
            DefinitionGraph(graph.graph_id, tuple(component_nodes), component_edges)
        )
    return tuple(components)


def choose_core(components: tuple[DefinitionGraph, ...]) -> DefinitionGraph:
    """Return the Core: the largest component, which must be the only largest.

    Parameters
    ----------
    components
        The components with a cycle, numbered as find_components() gives
        them.

    Returns
    -------
    DefinitionGraph
        Component 0.

    Raises
    ------
    ValueError
        If there is no component, or if components 0 and 1 have the same
        size, so that no single component is the largest.
    """
    if not components:
        message = "no component with a cycle, so there is no Core"
        raise ValueError(message)
    core = components[0]
    if len(components) > 1 and len(components[1].nodes) == len(core.nodes):
        node_count = len(core.nodes)
        message = (
            f"the two largest components both have {node_count} nodes,"
            " so no single one is the Core"
        )
        raise ValueError(message)
    return core


def find_core(graph: DefinitionGraph) -> DefinitionGraph:
    """Find the Core: the largest strongly connected component.

    choose_core() raises ValueError when the graph has no cycle, or when
    its two largest components have the same size.

    Parameters
    ----------
    graph
        A definition graph.

    Returns
    -------
    DefinitionGraph
        The Core's nodes and the edges between them, in file order, with
        the graph's GraphId.
    """
    return choose_core(find_components(graph))
