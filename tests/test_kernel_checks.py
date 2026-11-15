"""Tests for src/defgraph/kernel/checks.py.

Each check must pass the right answer and refuse each kind of wrong one.
The right answers are those worked out by hand in test_kernel.py and
test_components.py, and those of the brute force in tests/brute_force.py,
which never runs the code that the checks are meant to test. Each wrong
answer below changes the right one in one way.
"""

from pathlib import Path

import pytest

from brute_force import find_component_node_sets, find_kernel_nodes
from defgraph.graph.graph_io import read_graph
from defgraph.graph.types import (
    ALL_GRAPH_IDS,
    DefinitionGraph,
    Edge,
    GraphId,
    Node,
    get_edge_sort_key,
    get_node_sort_key,
    parse_graph_path,
)
from defgraph.kernel.checks import check_components, check_kernel
from defgraph.kernel.components import find_components
from defgraph.kernel.kernel import find_kernel, select_part
from random_graphs import make_random_graph

SAMPLE_DIR = Path(__file__).resolve().parent / "graph_sample"
HOT = Node("hot", "a")
MEAT = Node("meat", "n")
BARK_NOUN, TREE = Node("bark", "n"), Node("tree", "n")
DOG, BARK_VERB = Node("dog", "n"), Node("bark", "v")


def read_pwn_all_l0():
    return read_graph(SAMPLE_DIR, parse_graph_path("pwn/all/L0"))


def test_the_answers_for_every_sample_graph_pass():
    for graph_id in ALL_GRAPH_IDS:
        graph = read_graph(SAMPLE_DIR, graph_id)
        check_kernel(graph, find_kernel(graph))
        check_components(graph, find_components(graph))


def order_components(graph, node_sets):
    """Make components from node sets, numbered by docs/kernel_and_core.md §2."""
    keyed_components = []
    for node_set in node_sets:
        component = select_part(graph, set(node_set))
        first_number = graph.nodes.index(component.nodes[0])
        keyed_components.append(((-len(component.nodes), first_number), component))
    keyed_components.sort(key=lambda keyed_component: keyed_component[0])
    components = []
    for _, component in keyed_components:
        components.append(component)
    return tuple(components)


def test_the_answers_of_the_brute_force_pass():
    for seed in range(300):
        graph = make_random_graph(seed, node_count=10, edge_count=6 + seed % 20)
        kernel_nodes = find_kernel_nodes(graph)
        if kernel_nodes:
            check_kernel(graph, select_part(graph, kernel_nodes))
        node_sets = find_component_node_sets(graph)
        check_components(graph, order_components(graph, node_sets))


def test_a_kernel_without_a_node_that_reaches_a_cycle_is_refused():
    # hot -> dog reaches a cycle, so leaving hot out lets an edge in.
    graph = read_pwn_all_l0()
    kernel_nodes = set(find_kernel(graph).nodes)
    with pytest.raises(ValueError, match="enters the Kernel from outside"):
        check_kernel(graph, select_part(graph, kernel_nodes - {HOT}))


def test_a_kernel_with_a_node_that_reaches_no_cycle_is_refused():
    # meat's only edge out goes to sausage, which is not in the Kernel.
    graph = read_pwn_all_l0()
    kernel_nodes = set(find_kernel(graph).nodes)
    with pytest.raises(ValueError, match="has no edge out"):
        check_kernel(graph, select_part(graph, kernel_nodes | {MEAT}))


def test_a_kernel_without_a_whole_cycle_is_refused():
    # bark (n) <-> tree is a cycle that no other Kernel node reaches, so
    # leaving both out lets no edge in: only the cycle outside shows it.
    graph = read_pwn_all_l0()
    kernel_nodes = set(find_kernel(graph).nodes)
    wrong_kernel = select_part(graph, kernel_nodes - {BARK_NOUN, TREE})
    with pytest.raises(ValueError, match="outside the Kernel hold a cycle"):
        check_kernel(graph, wrong_kernel)


def test_a_kernel_without_one_of_its_edges_is_refused():
    graph = read_pwn_all_l0()
    kernel = find_kernel(graph)
    wrong_kernel = DefinitionGraph(graph.graph_id, kernel.nodes, kernel.edges[1:])
    with pytest.raises(ValueError, match="every edge between its nodes"):
        check_kernel(graph, wrong_kernel)


def test_a_kernel_of_another_graph_or_with_another_node_is_refused():
    graph = read_pwn_all_l0()
    kernel = find_kernel(graph)
    other_graph_id = GraphId("pwn", "all", "L1")
    with pytest.raises(ValueError, match="part of another graph"):
        check_kernel(graph, DefinitionGraph(other_graph_id, kernel.nodes, kernel.edges))
    zebra = Node("zebra", "n")
    nodes = tuple(sorted([*kernel.nodes, zebra], key=get_node_sort_key))
    edges = tuple(sorted([*kernel.edges, Edge(zebra, DOG)], key=get_edge_sort_key))
    with pytest.raises(ValueError, match="not the graph's"):
        check_kernel(graph, DefinitionGraph(graph.graph_id, nodes, edges))


def test_two_components_drawn_into_one_are_refused():
    # bark (n) <-> tree and dog <-> bark (v) share no edge.
    graph = read_pwn_all_l0()
    core, _, _ = find_components(graph)
    merged = select_part(graph, {BARK_NOUN, TREE, DOG, BARK_VERB})
    with pytest.raises(ValueError, match="component 1 is not strongly connected"):
        check_components(graph, (core, merged))


def test_a_missing_component_is_refused():
    graph = read_pwn_all_l0()
    core, tree_component, _ = find_components(graph)
    with pytest.raises(ValueError, match="still hold a cycle"):
        check_components(graph, (core, tree_component))


def test_a_component_too_small_to_be_one_is_refused():
    # By hand: a <-> b and b <-> c make one component a, b, c; a, b alone
    # is strongly connected but joins c through a cycle.
    nodes = (Node("a", "n"), Node("b", "n"), Node("c", "n"))
    a, b, c = nodes
    graph = DefinitionGraph(
        GraphId("jwn", "all", "L0"),
        nodes,
        (Edge(a, b), Edge(b, a), Edge(b, c), Edge(c, b)),
    )
    check_components(graph, (graph,))
    with pytest.raises(ValueError, match="still hold a cycle"):
        check_components(graph, (select_part(graph, {a, b}),))


def test_components_out_of_order_are_refused():
    # Of the two components of size 2, bark (n) comes before dog in nodes.tsv.
    graph = read_pwn_all_l0()
    core, tree_component, dog_component = find_components(graph)
    with pytest.raises(ValueError, match="component 2 is out of order"):
        check_components(graph, (core, dog_component, tree_component))
    with pytest.raises(ValueError, match="component 1 is out of order"):
        check_components(graph, (tree_component, core, dog_component))


def test_a_node_in_two_components_is_refused():
    graph = read_pwn_all_l0()
    core, tree_component, _ = find_components(graph)
    with pytest.raises(ValueError, match="is in component 1 and component 2"):
        check_components(graph, (core, tree_component, tree_component))


def test_a_component_without_one_of_its_edges_is_refused():
    graph = read_pwn_all_l0()
    core, tree_component, dog_component = find_components(graph)
    wrong_core = DefinitionGraph(graph.graph_id, core.nodes, core.edges[1:])
    with pytest.raises(ValueError, match="component 0 does not hold every edge"):
        check_components(graph, (wrong_core, tree_component, dog_component))
