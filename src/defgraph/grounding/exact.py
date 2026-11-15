"""Exact grounding shares of small components, by listing every possible rest.

Nothing here reads or writes a file. A grounding set is held through its
rest, the nodes outside it; a node set is a grounding set exactly when its
rest holds no cycle, and every subset of such a rest holds none either. So
all of them are found by deciding the nodes one by one, in the order of
their numbers, and adding a node to the rest only when it closes no cycle
with the nodes added before it.

Random-order pruning of a grounding set visits its nodes in a uniformly
random order and moves each to the rest when it closes no cycle. A node
that closes a cycle at one moment closes one later too, since nodes are
only added to the rest; so the next node to move is a uniform choice among
the nodes that can move at that moment. The probability of every result is
therefore found by passing probability from each possible rest to those
one node larger, in order of size, and it is computed in exact fractions.

A node set is held as an integer whose bit i is 1 when node i (as numbered
by index_graph(component)) is in it.
"""

from __future__ import annotations

from fractions import Fraction

from defgraph.graph.types import IndexedGraph

# Components larger than this are estimated with Markov chains instead: the
# listing grows as two to the number of nodes.
LISTING_LIMIT = 20


def _to_masks(neighbors: tuple[tuple[int, ...], ...]) -> list[int]:
    """Return each node's neighbors as the bits of one integer."""
    masks = []
    for node_neighbors in neighbors:
        mask = 0
        for neighbor in node_neighbors:
            mask |= 1 << neighbor
        masks.append(mask)
    return masks


def closes_cycle(
    node: int, rest: int, out_masks: list[int], in_masks: list[int]
) -> bool:
    """Tell whether node lies on a cycle with the rest.

    Parameters
    ----------
    node
        A node outside the rest.
    rest
        The rest, as bits.
    out_masks
        For each node, the nodes it is used to define, as bits.
    in_masks
        For each node, the nodes used to define it, as bits.

    Returns
    -------
    bool
        True when a path through the rest leads from a node that node is
        used to define back to a node used to define it.
    """
    reached = out_masks[node] & rest
    frontier = reached
    while frontier:
        grown = 0
        bits = frontier
        while bits:
            lowest = bits & -bits
            grown |= out_masks[lowest.bit_length() - 1]
            bits ^= lowest
        frontier = grown & rest & ~reached
        reached |= frontier
    return reached & in_masks[node] != 0


def list_rest_sets(component: IndexedGraph) -> list[int]:
    """List every node set of a component that holds no cycle.

    Parameters
    ----------
    component
        A strongly connected component of at most LISTING_LIMIT nodes; an
        edge goes from a node to a node it is used to define.

    Returns
    -------
    list[int]
        Every possible rest, as bits, sorted by size and then by value.

    Raises
    ------
    ValueError
        If the component has more than LISTING_LIMIT nodes.
    """
    node_count = len(component.nodes)
    if node_count > LISTING_LIMIT:
        message = f"{node_count} nodes is above the listing limit {LISTING_LIMIT}"
        raise ValueError(message)
    out_masks = _to_masks(component.out_neighbors)
    in_masks = _to_masks(component.in_neighbors)
    rest_sets = [0]
    for node in range(node_count):
        larger_sets = []
        for rest in rest_sets:
            if not closes_cycle(node, rest, out_masks, in_masks):
                larger_sets.append(rest | (1 << node))
        rest_sets.extend(larger_sets)
    return sorted(rest_sets, key=lambda rest: (rest.bit_count(), rest))


def find_set_probabilities(
    component: IndexedGraph, size_penalty: int | None
) -> dict[int, Fraction]:
    """Return the exact probability of every minimal grounding set that can result.

    Parameters
    ----------
    component
        A strongly connected component of at most LISTING_LIMIT nodes.
    size_penalty
        The size penalty of the penalized random-order grounding set, or
        None for the random-order grounding set (pruning starts from the
        set of all nodes).

    Returns
    -------
    dict[int, Fraction]
        For each minimal grounding set, as bits, its probability. The
        probabilities add up to 1.
    """
    rest_sets = list_rest_sets(component)
    out_masks = _to_masks(component.out_neighbors)
    in_masks = _to_masks(component.in_neighbors)
    mass = _starting_mass(rest_sets, size_penalty)
    all_nodes = (1 << len(component.nodes)) - 1
    set_probabilities: dict[int, Fraction] = {}
    for rest in rest_sets:
        rest_mass = mass.get(rest, Fraction(0))
        if rest_mass == 0:
            continue
        movable = []
        for node in range(len(component.nodes)):
            is_free = not rest >> node & 1
            if is_free and not closes_cycle(node, rest, out_masks, in_masks):
                movable.append(node)
        if not movable:
            final_set = all_nodes & ~rest
            set_probabilities[final_set] = (
                set_probabilities.get(final_set, 0) + rest_mass
            )
            continue
        for node in movable:
            larger = rest | (1 << node)
            mass[larger] = mass.get(larger, Fraction(0)) + rest_mass / len(movable)
    return set_probabilities


def _starting_mass(
    rest_sets: list[int], size_penalty: int | None
) -> dict[int, Fraction]:
    """Return the probability of each possible rest before pruning.

    A grounding set with one node more is size_penalty times less likely, so
    a rest with one node more is size_penalty times more likely.
    """
    if size_penalty is None:
        return {0: Fraction(1)}
    weights = {}
    for rest in rest_sets:
        weights[rest] = Fraction(size_penalty) ** rest.bit_count()
    total = sum(weights.values())
    mass = {}
    for rest, weight in weights.items():
        mass[rest] = weight / total
    return mass


def find_node_shares(
    node_count: int, set_probabilities: dict[int, Fraction]
) -> list[Fraction]:
    """Return, for each node, the probability that the drawn set holds it.

    Parameters
    ----------
    node_count
        The number of nodes of the component.
    set_probabilities
        The probability of each set, as find_set_probabilities gives it.

    Returns
    -------
    list[Fraction]
        Item i is the grounding share of node i.
    """
    shares = [Fraction(0)] * node_count
    for node_set, probability in set_probabilities.items():
        for node in range(node_count):
            if node_set >> node & 1:
                shares[node] += probability
    return shares


def find_probability_of_none(
    nodes: list[int], set_probabilities: dict[int, Fraction]
) -> Fraction:
    """Return the probability that the drawn set holds none of the given nodes.

    Parameters
    ----------
    nodes
        Node numbers of the component.
    set_probabilities
        The probability of each set, as find_set_probabilities gives it.

    Returns
    -------
    Fraction
        The total probability of the sets that hold none of the nodes.
    """
    asked = 0
    for node in nodes:
        asked |= 1 << node
    total = Fraction(0)
    for node_set, probability in set_probabilities.items():
        if node_set & asked == 0:
            total += probability
    return total
