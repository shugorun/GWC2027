"""Mutual pairs and candidate pairs, as computations on records.

Nothing here reads or writes a file. A mutual pair is two nodes with edges
both ways (docs/comparison.md §10). A candidate pair of a mutual pair (a, b) is two
different nodes of another graph, one a translation of a and the other a
translation of b; the mutual pair is kept in the other graph when one of
its candidate pairs is a mutual pair there. A pair of two nodes is held
as a NodePair, its nodes in the order of nodes.tsv, so that (a, b) and
(b, a) are the same pair.
"""

from __future__ import annotations

from collections.abc import Container, Iterable
from dataclasses import dataclass

from defgraph.graph.rules import find_edges
from defgraph.graph.types import (
    Edge,
    GraphParts,
    Mention,
    Node,
    Sense,
    format_graph_path,
    get_node_sort_key,
)

# Two different nodes, the one that comes first in nodes.tsv first.
NodePair = tuple[Node, Node]


def make_node_pair(node: Node, other_node: Node) -> NodePair:
    """Put two different nodes in the order of nodes.tsv.

    Parameters
    ----------
    node
        One node.
    other_node
        Another node.

    Returns
    -------
    NodePair
        The node that comes first in nodes.tsv (by part of speech, then
        lemma), then the other one.

    Raises
    ------
    ValueError
        If the two are the same node.
    """
    if node == other_node:
        message = f"a pair needs two different nodes, not {node} twice"
        raise ValueError(message)
    if get_node_sort_key(node) < get_node_sort_key(other_node):
        return (node, other_node)
    return (other_node, node)


def get_node_pair_sort_key(pair: NodePair) -> tuple[str, str, str, str]:
    """Return the key that orders pairs as nodes.tsv orders their nodes.

    Parameters
    ----------
    pair
        A pair of nodes.

    Returns
    -------
    tuple[str, str, str, str]
        The part of speech and lemma of its first node, then of its second.
    """
    first_pos, first_lemma = get_node_sort_key(pair[0])
    second_pos, second_lemma = get_node_sort_key(pair[1])
    return (first_pos, first_lemma, second_pos, second_lemma)


def find_mutual_pairs(edges: Iterable[Edge]) -> tuple[NodePair, ...]:
    """Find the pairs of nodes with edges both ways.

    Parameters
    ----------
    edges
        The edges of a graph, each from the node used to define to the
        node it helps define.

    Returns
    -------
    tuple[NodePair, ...]
        The mutual pairs, each once, sorted by get_node_pair_sort_key.
    """
    edge_ends = set()
    for edge in edges:
        edge_ends.add((edge.source, edge.target))
    mutual_pairs = set()
    for source, target in edge_ends:
        if (target, source) in edge_ends:
            mutual_pairs.add(make_node_pair(source, target))
    return tuple(sorted(mutual_pairs, key=get_node_pair_sort_key))


def list_candidate_pairs(
    first_translations: Iterable[Node], second_translations: Iterable[Node]
) -> set[NodePair]:
    """List the candidate pairs of two nodes from their translations.

    Parameters
    ----------
    first_translations
        The nodes of the other graph that may stand for the first node.
    second_translations
        The nodes of the other graph that may stand for the second node.

    Returns
    -------
    set[NodePair]
        Every pair of two different nodes, one from each side. A node on
        both sides gives no pair with itself, and (x, y) and (y, x) are one
        pair.
    """
    second_nodes = tuple(second_translations)
    candidate_pairs = set()
    for first_translation in first_translations:
        for second_translation in second_nodes:
            if first_translation != second_translation:
                pair = make_node_pair(first_translation, second_translation)
                candidate_pairs.add(pair)
    return candidate_pairs


def is_kept(
    candidate_pairs: Iterable[NodePair], mutual_pairs: Container[NodePair]
) -> bool:
    """Tell whether one of the candidate pairs is a mutual pair of the other graph.

    Parameters
    ----------
    candidate_pairs
        The candidate pairs of a pair.
    mutual_pairs
        The mutual pairs of the other graph.

    Returns
    -------
    bool
        True when the pair is kept in the other graph.
    """
    return any(candidate_pair in mutual_pairs for candidate_pair in candidate_pairs)


def group_nodes_by_synset(senses: Iterable[Sense]) -> dict[str, tuple[Node, ...]]:
    """Group the nodes of the senses by synset.

    Parameters
    ----------
    senses
        The senses of a graph.

    Returns
    -------
    dict[str, tuple[Node, ...]]
        Synset -> the nodes with a sense in it, in the order given.
    """
    node_lists: dict[str, list[Node]] = {}
    for sense in senses:
        node_lists.setdefault(sense.synset, []).append(sense.node)
    nodes_by_synset = {}
    for synset, nodes in node_lists.items():
        nodes_by_synset[synset] = tuple(nodes)
    return nodes_by_synset


@dataclass(frozen=True, slots=True)
class SynsetIndex:
    """The senses and mentions of one graph, looked up by node and by synset.

    synsets_by_node holds the synsets of each node's senses, in the order
    of senses.tsv; nodes_by_synset the nodes with a sense in each synset;
    mentioned_nodes_by_synset the nodes that each synset's definition
    mentions, its own headwords included (a synset whose definition
    mentions no node is left out).
    """

    synsets_by_node: dict[Node, tuple[str, ...]]
    nodes_by_synset: dict[str, tuple[Node, ...]]
    mentioned_nodes_by_synset: dict[str, frozenset[Node]]


def index_synsets(senses: Iterable[Sense], mentions: Iterable[Mention]) -> SynsetIndex:
    """Look up the senses and mentions of one graph by node and by synset.

    Parameters
    ----------
    senses
        The senses of the graph.
    mentions
        The mentions of the graph, or none when only the senses are needed.

    Returns
    -------
    SynsetIndex
        The senses by node and by synset, and the mentioned nodes by
        synset.
    """
    sense_list = list(senses)
    synset_lists: dict[Node, list[str]] = {}
    for sense in sense_list:
        synset_lists.setdefault(sense.node, []).append(sense.synset)
    synsets_by_node = {}
    for node, synsets in synset_lists.items():
        synsets_by_node[node] = tuple(synsets)
    mentioned_sets: dict[str, set[Node]] = {}
    for mention in mentions:
        mentioned_sets.setdefault(mention.synset, set()).add(mention.node)
    mentioned_nodes_by_synset = {}
    for synset, mentioned_nodes in mentioned_sets.items():
        mentioned_nodes_by_synset[synset] = frozenset(mentioned_nodes)
    return SynsetIndex(
        synsets_by_node=synsets_by_node,
        nodes_by_synset=group_nodes_by_synset(sense_list),
        mentioned_nodes_by_synset=mentioned_nodes_by_synset,
    )


def find_defining_synsets(
    index: SynsetIndex, defined_node: Node, used_node: Node
) -> tuple[str, ...]:
    """Find the synsets that make the edge from `used_node` to `defined_node`.

    Parameters
    ----------
    index
        The senses and mentions of the graph.
    defined_node
        A node.
    used_node
        Another node.

    Returns
    -------
    tuple[str, ...]
        The synsets of the senses of `defined_node` whose definition
        mentions `used_node`, in the order of senses.tsv. The edge
        used_node -> defined_node exists exactly when there is one.
    """
    defining_synsets = []
    for synset in index.synsets_by_node.get(defined_node, ()):
        if used_node in index.mentioned_nodes_by_synset.get(synset, frozenset()):
            defining_synsets.append(synset)
    return tuple(defining_synsets)


def collect_synset_nodes(
    synsets: Iterable[str], nodes_by_synset: dict[str, tuple[Node, ...]]
) -> frozenset[Node]:
    """Collect the nodes of another graph that have a sense in some synsets.

    Parameters
    ----------
    synsets
        Synsets of one graph.
    nodes_by_synset
        Synset -> the nodes of the other graph with a sense in it.

    Returns
    -------
    frozenset[Node]
        The nodes of the other graph with a sense in one of the synsets:
        for all the synsets of a node, its translations.
    """
    nodes: set[Node] = set()
    for synset in synsets:
        nodes.update(nodes_by_synset.get(synset, ()))
    return frozenset(nodes)


def check_edges_follow_mentions(parts: GraphParts) -> None:
    """Check that the edges of a graph are those its mentions make.

    The rules that follow the synsets of an edge read mentions.tsv, so its
    edges must be those of edges.tsv (graph-5 of docs/graph_format.md).

    Parameters
    ----------
    parts
        All five files of a graph.

    Raises
    ------
    ValueError
        If the edges that find_edges makes from the senses and mentions
        differ from those of the graph.
    """
    formula_edges = find_edges(parts.senses, parts.mentions)
    if formula_edges != parts.graph.edges:
        file_only_count = len(set(parts.graph.edges) - set(formula_edges))
        mention_only_count = len(set(formula_edges) - set(parts.graph.edges))
        graph = format_graph_path(parts.graph.graph_id)
        message = (
            f"{graph}: the edges made from mentions.tsv differ from edges.tsv"
            f" ({file_only_count} only in edges.tsv,"
            f" {mention_only_count} only from mentions.tsv)"
        )
        raise ValueError(message)


def check_nodes_are_included(
    nodes: Iterable[Node], other_nodes: Iterable[Node]
) -> None:
    """Check that every node of one graph is a node of another.

    Every node of wkt/pwn_shared/L1 must be a node of pwn/shared/L1, since
    the sense selection pwn_shared keeps only the headwords of pwn/shared.

    Parameters
    ----------
    nodes
        The nodes of one graph.
    other_nodes
        The nodes of the other graph.

    Raises
    ------
    ValueError
        If a node of the first graph is not one of the other.
    """
    other_node_set = set(other_nodes)
    for node in nodes:
        if node not in other_node_set:
            message = f"{node} is not a node of the other graph"
            raise ValueError(message)
