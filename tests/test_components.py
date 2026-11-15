"""Tests for src/defgraph/kernel/components.py.

The expected components come from hand calculations on the sample graphs
(tests/graph_sample) and on small graphs written below, and from brute
force on small random graphs: two nodes are in one component when each
can reach the other (docs/kernel_and_core.md §1).
"""

from pathlib import Path

import pytest

from brute_force import find_component_node_sets
from defgraph.graph.graph_io import read_graph
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node, parse_graph_path
from defgraph.kernel.components import choose_core, find_components, find_core
from defgraph.kernel.kernel import select_part
from random_graphs import make_random_graph

SAMPLE_DIR = Path(__file__).resolve().parent / "graph_sample"
GRAPH_ID = GraphId("jwn", "all", "L0")


def make_graph(lemmas, lemma_pairs):
    """Make a graph of nouns from lemmas in file order and (source, target) pairs."""
    nodes = []
    for lemma in lemmas:
        nodes.append(Node(lemma, "n"))
    edges = []
    for source_lemma, target_lemma in lemma_pairs:
        edges.append(Edge(Node(source_lemma, "n"), Node(target_lemma, "n")))
    return DefinitionGraph(GRAPH_ID, tuple(nodes), tuple(edges))


def list_lemmas(components):
    """Return the lemmas of each component, in order."""
    lemmas_by_component = []
    for component in components:
        lemmas_by_component.append([node.lemma for node in component.nodes])
    return lemmas_by_component


def test_the_components_of_pwn_all_l0_are_the_ones_worked_out_by_hand():
    # By hand, from tests/graph_sample/pwn/all/L0/edges.tsv: animal, thing
    # and move each define the other two; dog <-> bark (v); bark (n) <->
    # tree. dog cannot reach animal (dog -> domestic_dog, st._bernard,
    # bark (v); bark (v) -> dog, domestic_dog), so these are three
    # components. Sizes 3, 2, 2; of the two of size 2, bark (n) is node 2
    # of nodes.tsv and dog node 3, so bark (n) <-> tree comes first.
    graph = read_graph(SAMPLE_DIR, parse_graph_path("pwn/all/L0"))
    animal, thing, move = Node("animal", "n"), Node("thing", "n"), Node("move", "v")
    bark_noun, tree = Node("bark", "n"), Node("tree", "n")
    dog, bark_verb = Node("dog", "n"), Node("bark", "v")

    components = find_components(graph)

    assert components == (
        DefinitionGraph(
            graph.graph_id,
            (animal, thing, move),
            (
                Edge(animal, thing),
                Edge(animal, move),
                Edge(thing, animal),
                Edge(thing, move),
                Edge(move, animal),
                Edge(move, thing),
            ),
        ),
        DefinitionGraph(
            graph.graph_id,
            (bark_noun, tree),
            (Edge(bark_noun, tree), Edge(tree, bark_noun)),
        ),
        DefinitionGraph(
            graph.graph_id,
            (dog, bark_verb),
            (Edge(dog, bark_verb), Edge(bark_verb, dog)),
        ),
    )
    assert find_core(graph) == components[0]


def test_the_japanese_l1_sample_graph_has_the_components_worked_out():
    # By hand: もの, 動物 and 動く define each other; 木 <-> 木の皮 (only in
    # L1); 犬 <-> 吠える. 木 is node 3 of nodes.tsv and 犬 node 6.
    graph = read_graph(SAMPLE_DIR, parse_graph_path("jwn/all/L1"))
    assert list_lemmas(find_components(graph)) == [
        ["もの", "動物", "動く"],
        ["木", "木の皮"],
        ["犬", "吠える"],
    ]


def test_a_larger_component_comes_before_one_with_an_earlier_node():
    # By hand: a <-> b holds node 0 but has 2 nodes; c -> d -> e -> c has 3.
    graph = make_graph(
        ["a", "b", "c", "d", "e"],
        [("a", "b"), ("b", "a"), ("c", "d"), ("d", "e"), ("e", "c")],
    )
    assert list_lemmas(find_components(graph)) == [["c", "d", "e"], ["a", "b"]]


def test_of_two_components_of_one_size_the_one_with_the_earlier_node_comes_first():
    # By hand: c <-> d and a <-> e both have 2 nodes; a is node 0, c node 2.
    # b lies on no cycle, so it is in no component.
    graph = make_graph(
        ["a", "b", "c", "d", "e"],
        [("a", "e"), ("b", "c"), ("c", "d"), ("d", "c"), ("e", "a")],
    )
    assert list_lemmas(find_components(graph)) == [["a", "e"], ["c", "d"]]


def test_a_graph_without_a_cycle_has_no_component_and_no_core():
    graph = make_graph(["a", "b", "c"], [("a", "b"), ("a", "c"), ("b", "c")])
    assert find_components(graph) == ()
    with pytest.raises(ValueError, match="no component with a cycle"):
        find_core(graph)


def test_the_core_must_be_the_only_largest_component():
    # By hand: a <-> b and c <-> d both have 2 nodes, so no Core; adding
    # d -> e -> c makes c, d, e the only component of 3 nodes.
    tied_graph = make_graph(
        ["a", "b", "c", "d"], [("a", "b"), ("b", "a"), ("c", "d"), ("d", "c")]
    )
    with pytest.raises(ValueError, match="both have 2 nodes"):
        find_core(tied_graph)
    untied_graph = make_graph(
        ["a", "b", "c", "d", "e"],
        [("a", "b"), ("b", "a"), ("c", "d"), ("d", "c"), ("d", "e"), ("e", "c")],
    )
    assert [node.lemma for node in find_core(untied_graph).nodes] == ["c", "d", "e"]


def test_choose_core_returns_component_0_when_it_is_the_only_one():
    graph = make_graph(["a", "b"], [("a", "b"), ("b", "a")])
    components = find_components(graph)
    assert choose_core(components) == graph
    with pytest.raises(ValueError, match="no component with a cycle"):
        choose_core(())


def test_the_components_are_those_found_by_brute_force():
    # Brute force (tests/brute_force.py) compares what each node can reach.
    # Graphs of 10 nodes and 4 to 26 edges.
    for seed in range(400):
        graph = make_random_graph(seed, node_count=10, edge_count=4 + seed % 23)
        components = find_components(graph)

        node_sets = set()
        for component in components:
            node_sets.add(frozenset(component.nodes))
            # Each component holds every edge between its nodes.
            assert component == select_part(graph, set(component.nodes))
        assert node_sets == find_component_node_sets(graph)
        assert len(node_sets) == len(components)  # no component twice

        # Numbered largest first, then by the first node in nodes.tsv.
        order_keys = []
        for component in components:
            first_number = graph.nodes.index(component.nodes[0])
            order_keys.append((-len(component.nodes), first_number))
        assert order_keys == sorted(order_keys)
