"""The sizes of a graph, of its Kernel and of its components.

Nothing here reads or writes a file. The sizes are counts of what the
Kernel stage finds, with the counts of the graph a reader needs beside
them: how many definitions (one per synset with a sense in the graph),
senses and mutual pairs it has, and how large its largest component other
than the Core is.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from defgraph.graph.types import DefinitionGraph, Sense
from defgraph.kernel.components import choose_core
from defgraph.mutual_pairs.pairs import find_mutual_pairs


@dataclass(frozen=True, slots=True)
class GraphSizes:
    """The sizes of one graph, in the order sizes.tsv writes them.

    component_count and component_node_count count the components with a
    cycle; largest_other_component_node_count is the number of nodes of
    the largest of them other than the Core, 0 when the Core is the only
    one.
    """

    node_count: int
    edge_count: int
    sense_count: int
    definition_count: int
    mutual_pair_count: int
    kernel_node_count: int
    kernel_edge_count: int
    component_count: int
    component_node_count: int
    core_node_count: int
    core_edge_count: int
    largest_other_component_node_count: int


def count_graph_sizes(
    graph: DefinitionGraph,
    senses: Sequence[Sense],
    kernel: DefinitionGraph,
    components: tuple[DefinitionGraph, ...],
) -> GraphSizes:
    """Count the sizes of a graph, its Kernel and its components.

    The Core is the component components.choose_core picks, which stops
    if no single component is the largest.

    Parameters
    ----------
    graph
        The definition graph.
    senses
        Its senses.
    kernel
        Its Kernel.
    components
        Its components with a cycle, the Core first (find_components).

    Returns
    -------
    GraphSizes
        The counts.
    """
    core = choose_core(components)
    synsets = set()
    for sense in senses:
        synsets.add(sense.synset)
    component_node_count = 0
    largest_other_size = 0
    for number, component in enumerate(components):
        component_node_count += len(component.nodes)
        if number > 0:
            largest_other_size = max(largest_other_size, len(component.nodes))
    return GraphSizes(
        node_count=len(graph.nodes),
        edge_count=len(graph.edges),
        sense_count=len(senses),
        definition_count=len(synsets),
        mutual_pair_count=len(find_mutual_pairs(graph.edges)),
        kernel_node_count=len(kernel.nodes),
        kernel_edge_count=len(kernel.edges),
        component_count=len(components),
        component_node_count=component_node_count,
        core_node_count=len(core.nodes),
        core_edge_count=len(core.edges),
        largest_other_component_node_count=largest_other_size,
    )
