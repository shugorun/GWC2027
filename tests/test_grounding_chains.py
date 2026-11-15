"""Tests for the Markov chain code: grounding/compiled.py, chains.py and checks.py.

A grounding set is held through its rest: the nodes outside the set.

Expected values come from brute force (every set of nodes or every order of
visits tried, following the definitions of docs/grounding.md word for word), from
exact fractions (the heat-bath kernel against the penalized distribution),
or from hand calculations written in the comments. The compiled functions
run as plain Python here (tests/conftest.py); tests/test_compiled.py runs
them compiled.
"""

import itertools
import random
from fractions import Fraction

import numpy as np
import pytest

from brute_force import find_grounding_node_sets, has_cycle_without
from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node
from defgraph.grounding.chains import (
    STARTS,
    ChainSettings,
    draw_heat_bath_numbers,
    make_component_arrays,
    new_rest_state,
    new_search_space,
    run_markov_chain,
    start_rest_state,
)
from defgraph.grounding.checks import GroundingSetError, check_minimal_grounding_set
from defgraph.grounding.compiled import (
    HeatBathDraws,
    add_if_no_cycle,
    prune_in_random_order,
    put_in_set,
    run_heat_bath_updates,
)
from defgraph.kernel.components import find_components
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


def largest_components(seeds, node_count, edge_count):
    """Return the largest component of each random graph that has one of 3+ nodes."""
    found = []
    for seed in seeds:
        components = find_components(make_random_graph(seed, node_count, edge_count))
        if components and len(components[0].nodes) >= 3:
            found.append(components[0])
    return found


def numbers_of(component, node_set):
    """Return the node numbers of a set of nodes."""
    numbers = []
    for number, node in enumerate(component.nodes):
        if node in node_set:
            numbers.append(number)
    return frozenset(numbers)


def nodes_of(component, numbers):
    """Return the nodes of a set of node numbers."""
    nodes = set()
    for number in numbers:
        nodes.add(component.nodes[number])
    return frozenset(nodes)


def grounding_number_sets(component):
    """Return every grounding set of a component as node numbers, in a fixed order."""
    number_sets = []
    for node_set in find_grounding_node_sets(component):
        number_sets.append(numbers_of(component, node_set))
    return sorted(number_sets, key=sorted)


def is_minimal_by_definition(number_set, grounding_sets):
    """Tell whether a set is a grounding set whose every node is essential."""
    if number_set not in grounding_sets:
        return False
    return all(number_set - {node} not in grounding_sets for node in number_set)


def state_holding(component, set_numbers):
    """Return the rest state whose grounding set is set_numbers (node numbers)."""
    indexed = index_graph(component)
    arrays = make_component_arrays(indexed)
    state = new_rest_state(len(indexed.nodes))
    space = new_search_space(len(indexed.nodes))
    for node in range(len(indexed.nodes)):
        if node not in set_numbers:
            assert add_if_no_cycle(node, state, arrays, space)
    return state


def set_of(state):
    """Return the node numbers of the grounding set of a rest state."""
    return frozenset(np.flatnonzero(state.is_in_rest == 0).tolist())


def update_once(component, set_numbers, node, uniform, put_in_probability):
    """Run one heat-bath update on the set and return the set it gives."""
    indexed = index_graph(component)
    state = state_holding(component, set_numbers)
    draws = HeatBathDraws(np.array([node]), np.array([uniform]))
    space = new_search_space(len(indexed.nodes))
    arrays = make_component_arrays(indexed)
    run_heat_bath_updates(draws, put_in_probability, state, arrays, space)
    return set_of(state)


def check_order(component, state):
    """Assert that the rest is listed in a valid topological order."""
    indexed = index_graph(component)
    rest_nodes = []
    for place in range(int(state.rest_count[0])):
        node = int(state.topological_order[place])
        assert state.position[node] == place
        rest_nodes.append(node)
    assert sorted(rest_nodes) == np.flatnonzero(state.is_in_rest == 1).tolist()
    for node in rest_nodes:
        for target in indexed.out_neighbors[node]:
            assert (
                not state.is_in_rest[target]
                or state.position[node] < state.position[target]
            )


# --- the independent checker ---------------------------------------------


def test_checker_accepts_a_minimal_grounding_set_and_rejects_others():
    # The cycle a -> b -> c -> a. {a} is a minimal grounding set; a rest of
    # all three holds the cycle; in {a, b}, a is redundant, since a rest of
    # c and a holds only the edge c -> a.
    pairs = [("a", "b"), ("b", "c"), ("c", "a")]
    triangle = index_graph(make_graph(["a", "b", "c"], pairs))
    check_minimal_grounding_set(triangle, [0, 1, 1])
    with pytest.raises(GroundingSetError, match="cycle"):
        check_minimal_grounding_set(triangle, [1, 1, 1])
    with pytest.raises(GroundingSetError, match="redundant"):
        check_minimal_grounding_set(triangle, [0, 0, 1])


def test_checker_agrees_with_brute_force_on_every_set():
    for component in largest_components(range(6), 7, 14):
        indexed = index_graph(component)
        grounding_sets = set(grounding_number_sets(component))
        node_count = len(component.nodes)
        for mask in range(1 << node_count):
            number_set = frozenset(n for n in range(node_count) if mask >> n & 1)
            is_in_rest = [0 if n in number_set else 1 for n in range(node_count)]
            if is_minimal_by_definition(number_set, grounding_sets):
                check_minimal_grounding_set(indexed, is_in_rest)
                continue
            with pytest.raises(GroundingSetError):
                check_minimal_grounding_set(indexed, is_in_rest)


# --- one node in or out ----------------------------------------------------


def test_adding_and_putting_back_keep_a_valid_order():
    # Every answer of add_if_no_cycle is checked by brute force: a node can
    # leave the set exactly when the graph without the other nodes of the
    # set holds no cycle.
    generator = random.Random(3)
    for component in largest_components(range(10), 8, 18):
        indexed = index_graph(component)
        arrays = make_component_arrays(indexed)
        state = new_rest_state(len(indexed.nodes))
        space = new_search_space(len(indexed.nodes))
        for _ in range(200):
            node = generator.randrange(len(indexed.nodes))
            if state.is_in_rest[node]:
                put_in_set(node, state)
                check_order(component, state)
                continue
            other_set_nodes = nodes_of(component, set_of(state) - {node})
            expected = not has_cycle_without(component, other_set_nodes)
            assert add_if_no_cycle(node, state, arrays, space) == expected
            check_order(component, state)


def test_heat_bath_updates_follow_their_rule():
    # With a uniform number below the put-in probability (here 1/3) the node
    # goes into the set; otherwise it leaves the set when it is redundant.
    component = largest_components([1], 6, 12)[0]
    grounding_sets = set(grounding_number_sets(component))
    nodes = range(len(component.nodes))
    for set_numbers, node in itertools.product(
        sorted(grounding_sets, key=sorted), nodes
    ):
        assert update_once(component, set_numbers, node, 0.0, 1 / 3) == set_numbers | {
            node
        }
        if set_numbers - {node} in grounding_sets:
            expected = set_numbers - {node}
        else:
            expected = set_numbers
        assert update_once(component, set_numbers, node, 0.9, 1 / 3) == expected


def build_kernel(component, size_penalty):
    """Return the kernel of the code's heat-bath update as exact fractions.

    A node is picked out of n with probability 1/n; the update then puts it
    in the set with probability 1/(1 + penalty), and otherwise tries to take
    it out.
    """
    node_count = len(component.nodes)
    put_in = Fraction(1, 1 + size_penalty)
    kernel = {}
    states = grounding_number_sets(component)
    cases = itertools.product(
        states, range(node_count), ((0.0, put_in), (0.99, 1 - put_in))
    )
    for set_numbers, node, (uniform, branch) in cases:
        target = update_once(component, set_numbers, node, uniform, float(put_in))
        key = (set_numbers, target)
        kernel[key] = kernel.get(key, 0) + Fraction(1, node_count) * branch
    return states, kernel


@pytest.mark.parametrize("size_penalty", [1, 8])
def test_the_heat_bath_kernel_keeps_the_penalized_distribution(size_penalty):
    # The penalized distribution gives a grounding set S the weight
    # penalty^(-|S|). Detailed balance and stationarity are checked in
    # exact fractions.
    for component in largest_components(range(4), 6, 11):
        states, kernel = build_kernel(component, size_penalty)
        weight = {}
        for state in states:
            weight[state] = Fraction(1, size_penalty ** len(state))
        for (source, target), probability in kernel.items():
            back = kernel.get((target, source), 0)
            assert weight[source] * probability == weight[target] * back
        for target in states:
            inflow = 0
            for source in states:
                inflow += weight[source] * kernel.get((source, target), 0)
            assert inflow == weight[target]


# --- random-order pruning --------------------------------------------------


def prune_by_definition(component, set_numbers, order):
    """Visit nodes in order, removing each whose removal leaves a grounding set."""
    current = set(set_numbers)
    for node in order:
        other_set_nodes = nodes_of(component, current - {node})
        if not has_cycle_without(component, other_set_nodes):
            current.remove(node)
    return frozenset(current)


def test_pruning_gives_the_set_of_the_definition_for_every_order():
    generator = random.Random(5)
    for component in largest_components(range(5), 7, 14):
        indexed = index_graph(component)
        arrays = make_component_arrays(indexed)
        start = generator.choice(grounding_number_sets(component))
        for order in itertools.permutations(sorted(start)):
            state = state_holding(component, start)
            space = new_search_space(len(indexed.nodes))
            prune_in_random_order(np.array(order), state, arrays, space)
            assert set_of(state) == prune_by_definition(component, start, order)
            check_minimal_grounding_set(indexed, state.is_in_rest.tolist())


# --- starting and running a chain ------------------------------------------


def make_star_component():
    """Make a center node a with three leaves, each a mutual pair with a."""
    pairs = []
    for leaf in ("b", "c", "d"):
        pairs += [("a", leaf), (leaf, "a")]
    # Edges are listed in file order: by source, then by target.
    return index_graph(make_graph(["a", "b", "c", "d"], sorted(pairs)))


def test_the_four_ways_to_start():
    # In the star, the center a has degree 6 and each leaf degree 2. Taking
    # low-degree nodes into the rest first takes the three leaves, so the
    # set is {a}; taking high-degree nodes first takes a, so the set is the
    # leaves.
    star = make_star_component()
    arrays = make_component_arrays(star)
    generator = random.Random(1)
    starts = {}
    for start in STARTS:
        starts[start] = set_of(start_rest_state(start, star, arrays, generator))
    assert starts["all_nodes"] == {0, 1, 2, 3}
    assert starts["low_degree_first"] == {0}
    assert starts["high_degree_first"] == {1, 2, 3}
    assert starts["random_order"] in ({0}, {1, 2, 3})
    with pytest.raises(ValueError, match="unknown way to start"):
        start_rest_state("empty", star, arrays, generator)


def test_chain_settings_refuse_values_below_one():
    ChainSettings(1, 1, 1, 1)
    with pytest.raises(ValueError, match="at least 1"):
        ChainSettings(8, 0, 5, 10)
    with pytest.raises(ValueError, match="at least 1"):
        ChainSettings(0, 10, 5, 10)


def test_heat_bath_numbers_pick_every_node_and_repeat_with_the_seed():
    first = draw_heat_bath_numbers(random.Random(9), 5, 2000)
    second = draw_heat_bath_numbers(random.Random(9), 5, 2000)
    assert first.picked_nodes.tolist() == second.picked_nodes.tolist()
    assert sorted(set(first.picked_nodes.tolist())) == [0, 1, 2, 3, 4]
    assert first.uniforms.min() >= 0
    assert first.uniforms.max() < 1


def test_a_chain_gives_minimal_grounding_sets_and_repeats_with_its_seed():
    component = largest_components([2], 9, 20)[0]
    indexed = index_graph(component)
    grounding_sets = set(grounding_number_sets(component))
    settings = ChainSettings(8, 3, 2, 20)
    run = run_markov_chain(indexed, "random_order", settings, random.Random(4))
    again = run_markov_chain(indexed, "random_order", settings, random.Random(4))
    assert run.snapshots.tolist() == again.snapshots.tolist()
    for index, row in enumerate(run.snapshots):
        in_set = np.unpackbits(row)[: len(indexed.nodes)]
        number_set = frozenset(np.flatnonzero(in_set).tolist())
        assert is_minimal_by_definition(number_set, grounding_sets)
        assert run.sizes_after_pruning[index] == len(number_set)
        assert run.sizes_after_pruning[index] <= run.sizes_before_pruning[index]
