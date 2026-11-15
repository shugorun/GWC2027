"""Sampled subgraphs of the Core, grown by paths that leave them and come back.

Nothing here reads or writes a file. A sampled subgraph starts at a node of
the Core drawn uniformly. A first path, of at most FIRST_PATH_LIMIT steps,
leads from it back to itself. Then, again and again, a node of the
subgraph is drawn, one of its out-neighbors outside the subgraph is drawn,
and the shortest path of at most EAR_LIMIT steps from that neighbor back
into the subgraph is added, until the subgraph reaches its target size or
GROWTH_TRIES tries have passed; a path that would make it larger than its
largest size is not added. Each added path leaves the subgraph and comes
back, so the subgraph stays strongly connected. It holds every edge of the
Core between its nodes. The search for a path walks the neighbors in
number order, so the result depends only on the generator.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from defgraph.graph.types import DefinitionGraph, Edge, IndexedGraph
from defgraph.kernel.components import find_components

FIRST_PATH_LIMIT = 6
EAR_LIMIT = 4
GROWTH_TRIES = 300


def find_path_back(
    core: IndexedGraph, start: int, subgraph_nodes: set[int], depth_limit: int
) -> list[int] | None:
    """Find the shortest path from start whose next edge enters the subgraph.

    Parameters
    ----------
    core
        The Core; an edge goes from a node to a node it is used to define.
    start
        The node the path starts at.
    subgraph_nodes
        The nodes the path must lead back into.
    depth_limit
        The largest number of steps searched.

    Returns
    -------
    list[int] | None
        The path's nodes from start to the last node before the edge into
        the subgraph, found breadth first with neighbors in number order;
        None when no such path is within depth_limit steps.
    """
    parent = {start: -1}
    frontier = [start]
    for _ in range(depth_limit):
        next_frontier: list[int] = []
        for node in frontier:
            if _enters(core, node, subgraph_nodes):
                return _trace_back(parent, node)
            _extend(core, node, parent, next_frontier)
        frontier = next_frontier
    return None


def _enters(core: IndexedGraph, node: int, subgraph_nodes: set[int]) -> bool:
    """Tell whether an edge out of node enters the subgraph."""
    return any(target in subgraph_nodes for target in core.out_neighbors[node])


def _extend(
    core: IndexedGraph, node: int, parent: dict[int, int], next_frontier: list[int]
) -> None:
    """Add node's unseen out-neighbors to the next step of the search."""
    for target in core.out_neighbors[node]:
        if target not in parent:
            parent[target] = node
            next_frontier.append(target)


def _trace_back(parent: dict[int, int], node: int) -> list[int]:
    """Return the path from the search's start to node."""
    path = [node]
    while parent[path[-1]] != -1:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def grow_subgraph_nodes(
    core: IndexedGraph, target_size: int, largest_size: int, generator: random.Random
) -> list[int] | None:
    """Grow the nodes of one sampled subgraph.

    Parameters
    ----------
    core
        The Core.
    target_size
        The growth stops once the subgraph has at least this many nodes.
    largest_size
        No path is added that would make the subgraph larger than this.
    generator
        The random generator of the sampled subgraphs.

    Returns
    -------
    list[int] | None
        The subgraph's node numbers, sorted; None when its start node has no
        path back to itself within FIRST_PATH_LIMIT steps.
    """
    start = generator.randrange(len(core.nodes))
    first_path = find_path_back(core, start, {start}, FIRST_PATH_LIMIT)
    if first_path is None:
        return None
    subgraph_nodes = set(first_path)
    for _ in range(GROWTH_TRIES):
        if len(subgraph_nodes) >= target_size:
            break
        _try_to_add_path(core, subgraph_nodes, largest_size, generator)
    return sorted(subgraph_nodes)


def _try_to_add_path(
    core: IndexedGraph,
    subgraph_nodes: set[int],
    largest_size: int,
    generator: random.Random,
) -> None:
    """Draw a node and an out-neighbor outside, and add the path back if it fits."""
    node = generator.choice(sorted(subgraph_nodes))
    outside = []
    for target in core.out_neighbors[node]:
        if target not in subgraph_nodes:
            outside.append(target)
    if not outside:
        return
    path = find_path_back(core, generator.choice(outside), subgraph_nodes, EAR_LIMIT)
    if path is not None and len(subgraph_nodes) + len(path) <= largest_size:
        subgraph_nodes.update(path)


def make_subgraph(
    core_graph: DefinitionGraph, node_numbers: Sequence[int]
) -> DefinitionGraph:
    """Return the subgraph of the Core on the given nodes, with every edge between them.

    Parameters
    ----------
    core_graph
        The Core as a graph, numbered as index_graph numbers it.
    node_numbers
        The subgraph's node numbers, sorted.

    Returns
    -------
    DefinitionGraph
        Its nodes and edges in the order of the Core's files.

    Raises
    ------
    ValueError
        If the subgraph is not strongly connected.
    """
    nodes = []
    for number in node_numbers:
        nodes.append(core_graph.nodes[number])
    node_set = set(nodes)
    edges: list[Edge] = []
    for edge in core_graph.edges:
        if edge.source in node_set and edge.target in node_set:
            edges.append(edge)
    subgraph = DefinitionGraph(core_graph.graph_id, tuple(nodes), tuple(edges))
    components = find_components(subgraph)
    if len(components) != 1 or len(components[0].nodes) != len(nodes):
        message = "a sampled subgraph is not strongly connected"
        raise ValueError(message)
    return subgraph


def find_size_range(
    node_count: int, size_ranges: Sequence[tuple[int, int]]
) -> int | None:
    """Return the position of the size range that holds node_count, or None.

    Parameters
    ----------
    node_count
        A subgraph's number of nodes.
    size_ranges
        (smallest, largest) number of nodes of each range.

    Returns
    -------
    int | None
        The position of the range in size_ranges.
    """
    for position, (smallest, largest) in enumerate(size_ranges):
        if smallest <= node_count <= largest:
            return position
    return None
