"""The rules of docs/graph_format.md §1, as computations on records.

Nothing here reads or writes a file. The preprocessing uses these rules to
make a graph, the checks use them to test one, and later stages use
index_graph to walk the edges.
"""

from __future__ import annotations

from collections.abc import Iterable

from defgraph.graph.types import (
    DefinitionGraph,
    Edge,
    IndexedGraph,
    Mention,
    Node,
    Segment,
    Sense,
    get_edge_sort_key,
)


def _group_nodes_by_synset(senses: Iterable[Sense]) -> dict[str, list[Node]]:
    """Group the nodes of the senses by synset."""
    nodes_by_synset: dict[str, list[Node]] = {}
    for sense in senses:
        nodes_by_synset.setdefault(sense.synset, []).append(sense.node)
    return nodes_by_synset


def _find_defined_nodes(
    nodes_by_synset: dict[str, list[Node]], mention: Mention
) -> list[Node]:
    """Return the nodes defined by the synset of a mention.

    Parameters
    ----------
    nodes_by_synset
        Synset -> the nodes of its senses.
    mention
        A mention.

    Returns
    -------
    list[Node]
        The nodes that have a sense in the mention's synset.

    Raises
    ------
    ValueError
        If no sense is in that synset; graph-2 and graph-3 say this
        cannot happen in a graph.
    """
    if mention.synset not in nodes_by_synset:
        message = f"a mention in {mention.synset}, which no sense has"
        raise ValueError(message)
    return nodes_by_synset[mention.synset]


def find_edges(
    senses: Iterable[Sense], mentions: Iterable[Mention]
) -> tuple[Edge, ...]:
    """Find the edges by the formula of docs/graph_format.md §1.

    For every mention of headword h in a segment of synset S, and every
    sense (w, S), there is an edge h -> w unless h is w. A mention in a
    synset that no sense has raises ValueError.

    Parameters
    ----------
    senses
        The senses of the graph.
    mentions
        The mentions of the graph.

    Returns
    -------
    tuple[Edge, ...]
        Each edge once, in the order of edges.tsv. An edge's source is the
        headword mentioned and its target the headword being defined.
    """
    nodes_by_synset = _group_nodes_by_synset(senses)
    edges = set()
    for mention in mentions:
        for defined_node in _find_defined_nodes(nodes_by_synset, mention):
            if defined_node != mention.node:
                edges.add(Edge(source=mention.node, target=defined_node))
    return tuple(sorted(edges, key=get_edge_sort_key))


def find_self_reference_mentions(
    senses: Iterable[Sense], mentions: Iterable[Mention]
) -> tuple[Mention, ...]:
    """Find the mentions of a headword in a definition of one of its own senses.

    A mention in a synset that no sense has raises ValueError.

    Parameters
    ----------
    senses
        The senses of the graph.
    mentions
        The mentions of the graph.

    Returns
    -------
    tuple[Mention, ...]
        Those mentions, in the order they were given. None of them is an
        edge (docs/graph_format.md §1).
    """
    nodes_by_synset = _group_nodes_by_synset(senses)
    self_reference_mentions = []
    for mention in mentions:
        if mention.node in _find_defined_nodes(nodes_by_synset, mention):
            self_reference_mentions.append(mention)
    return tuple(self_reference_mentions)


def select_segments(
    segments: Iterable[Segment], kept_senses: Iterable[Sense]
) -> tuple[Segment, ...]:
    """Keep the segments of the synsets that the kept senses are in.

    Parameters
    ----------
    segments
        The segments of the `all` graph of a dictionary.
    kept_senses
        The senses of a graph with another sense selection.

    Returns
    -------
    tuple[Segment, ...]
        Its segments, in the order they were given (across-3).
    """
    kept_synsets = set()
    for sense in kept_senses:
        kept_synsets.add(sense.synset)
    kept_segments = []
    for segment in segments:
        if segment.synset in kept_synsets:
            kept_segments.append(segment)
    return tuple(kept_segments)


def select_mentions(
    mentions: Iterable[Mention], kept_senses: Iterable[Sense]
) -> tuple[Mention, ...]:
    """Keep the mentions that fall in a kept synset and stand for a kept node.

    The text is read the same way whatever senses are kept: a graph with
    fewer senses never finds a mention that its `all` graph does not.

    Parameters
    ----------
    mentions
        The mentions of the `all` graph with the same multi-token matching.
    kept_senses
        The senses of a graph with another sense selection.

    Returns
    -------
    tuple[Mention, ...]
        Its mentions, in the order they were given (across-4).
    """
    kept_synsets = set()
    kept_nodes = set()
    for sense in kept_senses:
        kept_synsets.add(sense.synset)
        kept_nodes.add(sense.node)
    kept_mentions = []
    for mention in mentions:
        if mention.synset in kept_synsets and mention.node in kept_nodes:
            kept_mentions.append(mention)
    return tuple(kept_mentions)


def index_graph(graph: DefinitionGraph) -> IndexedGraph:
    """Give every node a number and list its neighbors by number.

    Node number i is graph.nodes[i], so every stage numbers nodes the same
    way: in the order of nodes.tsv.

    Parameters
    ----------
    graph
        The graph.

    Returns
    -------
    IndexedGraph
        For every node number, the sorted numbers of the nodes it is used
        to define (out_neighbors) and of the nodes used to define it
        (in_neighbors).
    """
    number_by_node = {}
    for number, node in enumerate(graph.nodes):
        number_by_node[node] = number
    out_neighbor_lists: list[list[int]] = []
    in_neighbor_lists: list[list[int]] = []
    for _ in graph.nodes:
        out_neighbor_lists.append([])
        in_neighbor_lists.append([])
    for edge in graph.edges:
        source_number = number_by_node[edge.source]
        target_number = number_by_node[edge.target]
        out_neighbor_lists[source_number].append(target_number)
        in_neighbor_lists[target_number].append(source_number)
    out_neighbors = []
    in_neighbors = []
    for number in range(len(graph.nodes)):
        out_neighbors.append(tuple(sorted(out_neighbor_lists[number])))
        in_neighbors.append(tuple(sorted(in_neighbor_lists[number])))
    return IndexedGraph(
        graph_id=graph.graph_id,
        nodes=graph.nodes,
        out_neighbors=tuple(out_neighbors),
        in_neighbors=tuple(in_neighbors),
    )
