"""Tests for src/defgraph/grounding/exact.py.

A grounding set is held through its rest: the nodes outside the set.

Expected values come from a hand calculation on a star (written below) and
from brute force on small random graphs: every set of nodes is tried to find
the grounding sets with their weights, and every order of visits is tried
to prune each one, following the definitions of docs/grounding.md word
for word.
"""

import itertools
from fractions import Fraction

import pytest

from brute_force import find_grounding_node_sets, has_cycle_without
from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node
from defgraph.grounding.checks import GroundingSetError, check_set_probabilities
from defgraph.grounding.exact import (
    LISTING_LIMIT,
    find_node_shares,
    find_probability_of_none,
    find_set_probabilities,
    list_rest_sets,
)
from defgraph.kernel.components import find_components
from random_graphs import make_random_graph

GRAPH_ID = GraphId("pwn", "all", "L1")


def make_star(leaf_count):
    """Make a center node and leaf_count leaves, each a mutual pair with the center."""
    lemmas = ["center"]
    for leaf in range(leaf_count):
        lemmas.append(f"leaf{leaf}")
    nodes = []
    for lemma in lemmas:
        nodes.append(Node(lemma, "n"))
    pairs = []
    for lemma in lemmas[1:]:
        pairs += [("center", lemma), (lemma, "center")]
    edges = []
    for source, target in sorted(pairs):
        edges.append(Edge(Node(source, "n"), Node(target, "n")))
    return index_graph(DefinitionGraph(GRAPH_ID, tuple(nodes), tuple(edges)))


@pytest.mark.parametrize("size_penalty", [1, 8, 16])
def test_star_leaf_share_matches_the_hand_calculation(size_penalty):
    # Possible rests of a star with k leaves: the center alone (weight
    # penalty), or any set of leaves (total weight (1 + penalty)^k, the empty
    # set included with weight 1). Pruning from a rest of the center alone
    # keeps all leaves in the set. Pruning from the empty rest (all nodes in
    # the set) leaves all leaves in the set only when the center is visited
    # first, with probability 1/(k + 1). Pruning from a rest of leaves adds
    # the other leaves to it, and the set is the center. So a leaf's share is
    # (penalty + 1/(k + 1)) / (penalty + (1 + penalty)^k).
    leaf_count = 3
    star = make_star(leaf_count)
    shares = find_node_shares(4, find_set_probabilities(star, size_penalty))
    expected = (size_penalty + Fraction(1, leaf_count + 1)) / (
        size_penalty + (1 + size_penalty) ** leaf_count
    )
    assert shares[0] == 1 - expected
    for leaf in range(1, 4):
        assert shares[leaf] == expected


def test_random_order_on_the_star_keeps_the_center_unless_it_comes_first():
    # The set is all leaves only when the center is visited first: 1/4.
    shares = find_node_shares(4, find_set_probabilities(make_star(3), None))
    assert shares == [Fraction(3, 4)] + [Fraction(1, 4)] * 3


def small_components():
    """Return the largest component of small random graphs, 3 to 6 nodes."""
    found = []
    for seed in range(12):
        components = find_components(make_random_graph(seed, 6, 11))
        if components and len(components[0].nodes) >= 3:
            found.append(components[0])
    return found


def prune_by_definition(component, node_set, order):
    """Visit nodes in order, removing each whose removal leaves a grounding set."""
    current = set(node_set)
    for node in order:
        if not has_cycle_without(component, current - {node}):
            current.remove(node)
    return frozenset(current)


def brute_force_probabilities(component, size_penalty):
    """Return the probability of each pruned set, by trying every set and order."""
    if size_penalty is None:
        starts = {frozenset(component.nodes): Fraction(1)}
    else:
        weights = {}
        for node_set in find_grounding_node_sets(component):
            weights[node_set] = Fraction(1, size_penalty ** len(node_set))
        total = sum(weights.values())
        starts = {node_set: weight / total for node_set, weight in weights.items()}
    probabilities = {}
    for node_set, start_probability in starts.items():
        orders = list(itertools.permutations(sorted(node_set, key=str)))
        for order in orders:
            pruned = prune_by_definition(component, node_set, order)
            share = start_probability / len(orders)
            probabilities[pruned] = probabilities.get(pruned, 0) + share
    return probabilities


def to_bits(component, node_set):
    """Return a set of nodes as the bits of an integer."""
    bits = 0
    for number, node in enumerate(component.nodes):
        if node in node_set:
            bits |= 1 << number
    return bits


@pytest.mark.parametrize("size_penalty", [None, 1, 8])
def test_set_probabilities_match_every_order_of_visits(size_penalty):
    for component in small_components():
        indexed = index_graph(component)
        expected = {}
        for node_set, probability in brute_force_probabilities(
            component, size_penalty
        ).items():
            expected[to_bits(component, node_set)] = probability
        assert find_set_probabilities(indexed, size_penalty) == expected


def test_rest_sets_are_the_complements_of_the_grounding_sets():
    for component in small_components():
        all_bits = (1 << len(component.nodes)) - 1
        expected = set()
        for node_set in find_grounding_node_sets(component):
            expected.add(all_bits & ~to_bits(component, node_set))
        rest_sets = list_rest_sets(index_graph(component))
        assert set(rest_sets) == expected
        assert len(rest_sets) == len(expected)


def test_probability_of_none_adds_up_the_sets_that_avoid_the_nodes():
    # On the star with penalty 8: the set avoids leaves 1 and 2 exactly when
    # it is the center alone, whose probability is the center-only set's.
    probabilities = find_set_probabilities(make_star(3), 8)
    center_only = probabilities[0b0001]
    assert find_probability_of_none([1, 2], probabilities) == center_only
    assert find_probability_of_none([], probabilities) == 1
    assert find_probability_of_none([0, 1], probabilities) == 0


def test_listing_refuses_a_component_above_the_limit():
    node_count = LISTING_LIMIT + 1
    nodes = []
    for number in range(node_count):
        nodes.append(Node(f"node{number:02d}", "n"))
    edges = []
    for number in range(node_count):
        edges.append(Edge(nodes[number], nodes[(number + 1) % node_count]))
    edges.sort(key=lambda edge: (edge.source.lemma, edge.target.lemma))
    ring = index_graph(DefinitionGraph(GRAPH_ID, tuple(nodes), tuple(edges)))
    with pytest.raises(ValueError, match="listing limit"):
        list_rest_sets(ring)


def test_the_check_of_exact_results_accepts_them_and_rejects_broken_ones():
    # The star's exact result passes. Broken copies must not: a set that is
    # not minimal (center and a leaf, bits 0b0011), a probability of 0, and
    # probabilities that no longer add up to 1.
    star = make_star(3)
    probabilities = find_set_probabilities(star, 8)
    check_set_probabilities(star, probabilities)
    for components in small_components():
        indexed = index_graph(components)
        check_set_probabilities(indexed, find_set_probabilities(indexed, 8))
    not_minimal = dict(probabilities)
    not_minimal[0b0011] = not_minimal.pop(0b0001)
    with pytest.raises(GroundingSetError, match="redundant"):
        check_set_probabilities(star, not_minimal)
    zero = dict(probabilities)
    zero[0b0001] = Fraction(0)
    with pytest.raises(GroundingSetError, match="not above 0"):
        check_set_probabilities(star, zero)
    short = dict(probabilities)
    short[0b0001] /= 2
    with pytest.raises(GroundingSetError, match="add up"):
        check_set_probabilities(star, short)
