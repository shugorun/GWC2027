"""An independent check that a drawn set is a minimal grounding set.

Nothing here reads or writes a file. The check uses other algorithms than
the sampler (compiled.py), so that an error in one is not repeated in the
other: the rest (the nodes outside the set) must hold no cycle, which
Kahn's algorithm decides by removing again and again a node with no edge
in from the remaining ones; and every node of the set must be essential,
which is decided from the nodes of the rest that each node of the rest
reaches, held as the bits of Python integers. All edges of the component
are used, covered edges included. The exact results of small components
are checked the same way, and their probabilities must add up to exactly 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from defgraph.graph.types import IndexedGraph


class GroundingSetError(ValueError):
    """A drawn set that is not a minimal grounding set of its component."""


def order_rest_nodes(component: IndexedGraph, is_in_rest: Sequence[int]) -> list[int]:
    """Put the rest in a topological order, or raise if it holds a cycle.

    Parameters
    ----------
    component
        A strongly connected component with its edges; an edge goes from
        a node to a node it is used to define.
    is_in_rest
        is_in_rest[i] is 1 when node i is outside the set, else 0.

    Returns
    -------
    list[int]
        The nodes of the rest, each after the nodes of the rest used to
        define it.

    Raises
    ------
    GroundingSetError
        If the rest holds a cycle: the set is not a grounding set.
    """
    edges_in_count = _count_rest_edges_in(component, is_in_rest)
    ordered = []
    for node, count in edges_in_count.items():
        if count == 0:
            ordered.append(node)
    index = 0
    while index < len(ordered):
        _release_targets(ordered[index], component, edges_in_count, ordered)
        index += 1
    if len(ordered) != len(edges_in_count):
        message = "the nodes outside the set hold a cycle: not a grounding set"
        raise GroundingSetError(message)
    return ordered


def _count_rest_edges_in(
    component: IndexedGraph, is_in_rest: Sequence[int]
) -> dict[int, int]:
    """Return, for each node of the rest, the number of edges into it from the rest."""
    edges_in_count = {}
    for node, in_rest in enumerate(is_in_rest):
        if in_rest:
            edges_in_count[node] = 0
    for node in edges_in_count:
        for target in component.out_neighbors[node]:
            if target in edges_in_count:
                edges_in_count[target] += 1
    return edges_in_count


def _release_targets(
    node: int,
    component: IndexedGraph,
    edges_in_count: dict[int, int],
    ordered: list[int],
) -> None:
    """Remove node's edges out; append each node of the rest left with no edge in."""
    for target in component.out_neighbors[node]:
        if target not in edges_in_count:
            continue
        edges_in_count[target] -= 1
        if edges_in_count[target] == 0:
            ordered.append(target)


def check_minimal_grounding_set(
    component: IndexedGraph, is_in_rest: Sequence[int]
) -> None:
    """Raise unless the set given by is_in_rest is a minimal grounding set.

    Parameters
    ----------
    component
        A strongly connected component with its edges; an edge goes from
        a node to a node it is used to define.
    is_in_rest
        is_in_rest[i] is 1 when node i is outside the set, else 0.

    Raises
    ------
    GroundingSetError
        If the rest holds a cycle, or if a node of the set closes no cycle
        with the rest (it is redundant).
    """
    ordered = order_rest_nodes(component, is_in_rest)
    reach = _find_reach(component, is_in_rest, ordered)
    for node, in_rest in enumerate(is_in_rest):
        if in_rest:
            continue
        reached_from_node = 0
        for target in component.out_neighbors[node]:
            if is_in_rest[target]:
                reached_from_node |= reach[target] | (1 << target)
        defining_rest_nodes = 0
        for source in component.in_neighbors[node]:
            if is_in_rest[source]:
                defining_rest_nodes |= 1 << source
        if reached_from_node & defining_rest_nodes == 0:
            message = f"node {node} of the set is redundant: the set is not minimal"
            raise GroundingSetError(message)


def _find_reach(
    component: IndexedGraph, is_in_rest: Sequence[int], ordered: list[int]
) -> dict[int, int]:
    """Return the bits of the nodes of the rest that each node of the rest reaches."""
    reach: dict[int, int] = {}
    for node in reversed(ordered):
        bits = 0
        for target in component.out_neighbors[node]:
            if is_in_rest[target]:
                bits |= reach[target] | (1 << target)
        reach[node] = bits
    return reach


def check_set_probabilities(
    component: IndexedGraph, set_probabilities: dict[int, Fraction]
) -> None:
    """Raise unless an exact result gives minimal grounding sets adding up to 1.

    Parameters
    ----------
    component
        A strongly connected component with its edges.
    set_probabilities
        For each set, as bits (bit i set when node i is in it), its exact
        probability, as exact.find_set_probabilities gives them.

    Raises
    ------
    GroundingSetError
        If a set is not a minimal grounding set, if a probability is not
        above 0, or if the probabilities do not add up to exactly 1.
    """
    node_count = len(component.nodes)
    for node_set, probability in set_probabilities.items():
        if probability <= 0:
            message = f"set {node_set:b} has probability {probability}, not above 0"
            raise GroundingSetError(message)
        is_in_rest = []
        for node in range(node_count):
            is_in_rest.append(0 if node_set >> node & 1 else 1)
        check_minimal_grounding_set(component, is_in_rest)
    total = sum(set_probabilities.values(), Fraction(0))
    if total != 1:
        message = f"the set probabilities add up to {total}, not 1"
        raise GroundingSetError(message)
