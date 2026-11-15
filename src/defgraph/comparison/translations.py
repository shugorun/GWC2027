"""Translations between the nodes of two graphs, and sense counts.

Nothing here reads or writes a file. Each comparison names its kind of
translation (directions.TRANSLATION_KINDS). By synsets (the main
comparison and sense_range_synsets), a translation of a
headword is a headword of the other graph with a sense in the same
synset. Only the senses that each graph's sense selection keeps count, so
every translation of a node is a node of the other graph. A synset has
one part of speech, so a node and its translations share theirs. By the
same headword (the other English comparisons), the translation of a
headword is itself, when the other graph has it: such a comparison asks
whether one word is grounded in both graphs, while a synset match would
also count its synonyms. A Wiktionary synset numbers a sense and is never
matched with a PWN synset (docs/graph_format.md §1). So between Wiktionary
and JWN (wiktionary_jwn), a Wiktionary node takes the senses of the same
PWN headword, and the synsets of those senses find its translations: the
pairs are those of the main comparison whose English headword is a
Wiktionary node.
"""

from __future__ import annotations

from collections.abc import Iterable

from defgraph.graph.types import (
    LANGUAGE_BY_DICTIONARY,
    GraphId,
    Node,
    Sense,
    get_node_sort_key,
    get_sense_sort_key,
)


def find_translations(
    source_senses: Iterable[Sense], target_senses: Iterable[Sense]
) -> dict[Node, tuple[Node, ...]]:
    """Find the translations of every node of the source graph.

    Parameters
    ----------
    source_senses
        The senses of the source graph.
    target_senses
        The senses of the target graph.

    Returns
    -------
    dict[Node, tuple[Node, ...]]
        For every node of the source graph, the nodes of the target graph
        with a sense in a synset of one of its senses, sorted by part of
        speech and lemma; an empty tuple when it has none. The keys are in
        the same order.
    """
    target_nodes_by_synset: dict[str, set[Node]] = {}
    for sense in target_senses:
        target_nodes_by_synset.setdefault(sense.synset, set()).add(sense.node)
    found: dict[Node, set[Node]] = {}
    for sense in source_senses:
        node_translations = found.setdefault(sense.node, set())
        node_translations.update(target_nodes_by_synset.get(sense.synset, set()))
    translations = {}
    for node in sorted(found, key=get_node_sort_key):
        translations[node] = tuple(sorted(found[node], key=get_node_sort_key))
    return translations


def is_same_language(source_id: GraphId, target_id: GraphId) -> bool:
    """Tell whether two graphs define their words in the same language.

    Parameters
    ----------
    source_id
        One graph.
    target_id
        The other graph.

    Returns
    -------
    bool
        True for two English graphs (PWN, Wiktionary) or two Japanese ones.
    """
    source_language = LANGUAGE_BY_DICTIONARY[source_id.dictionary]
    return source_language == LANGUAGE_BY_DICTIONARY[target_id.dictionary]


def find_same_headwords(
    source_senses: Iterable[Sense], target_senses: Iterable[Sense]
) -> dict[Node, tuple[Node, ...]]:
    """Find the translations of every source node within one language.

    Parameters
    ----------
    source_senses
        The senses of the source graph.
    target_senses
        The senses of the target graph, of the same language.

    Returns
    -------
    dict[Node, tuple[Node, ...]]
        For every node of the source graph, the same node when it is a
        node of the target graph, and an empty tuple when it is not. The
        keys are sorted by part of speech and lemma.
    """
    target_nodes = set()
    for sense in target_senses:
        target_nodes.add(sense.node)
    source_nodes = set()
    for sense in source_senses:
        source_nodes.add(sense.node)
    translations: dict[Node, tuple[Node, ...]] = {}
    for node in sorted(source_nodes, key=get_node_sort_key):
        translations[node] = (node,) if node in target_nodes else ()
    return translations


def lend_pwn_senses(
    wiktionary_senses: Iterable[Sense], pwn_senses: Iterable[Sense]
) -> tuple[Sense, ...]:
    """Give every Wiktionary node the PWN senses of the same headword.

    Parameters
    ----------
    wiktionary_senses
        The senses of a Wiktionary graph.
    pwn_senses
        The senses of a PWN graph.

    Returns
    -------
    tuple[Sense, ...]
        The senses of the PWN graph whose node is a node of the Wiktionary
        graph, in the order of senses.tsv. A Wiktionary node that is no
        PWN node gets none, and so no translation.
    """
    wiktionary_nodes = set()
    for sense in wiktionary_senses:
        wiktionary_nodes.add(sense.node)
    lent_senses = []
    for sense in pwn_senses:
        if sense.node in wiktionary_nodes:
            lent_senses.append(sense)
    return tuple(sorted(lent_senses, key=get_sense_sort_key))


def count_senses(senses: Iterable[Sense]) -> dict[Node, int]:
    """Count the senses of every node.

    Parameters
    ----------
    senses
        The senses that a graph's sense selection keeps.

    Returns
    -------
    dict[Node, int]
        The sense count of each node that has a sense.
    """
    sense_counts: dict[Node, int] = {}
    for sense in senses:
        sense_counts[sense.node] = sense_counts.get(sense.node, 0) + 1
    return sense_counts
