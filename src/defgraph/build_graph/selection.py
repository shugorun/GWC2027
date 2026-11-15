"""Keep the senses of each sense selection (docs/graph_format.md §5).

pwn/first keeps the first sense of each headword, jwn/checked the senses a
person confirmed, and pwn/shared the PWN senses whose synset has a sense
in jwn/all. The nodes of a graph are the headwords of its senses.
"""

from __future__ import annotations

from collections.abc import Iterable

from defgraph.build_graph.jwn_db import JwnSense
from defgraph.build_graph.wndb import PwnSense
from defgraph.graph.types import (
    Node,
    Sense,
    SenseSelection,
    get_node_sort_key,
    get_sense_sort_key,
)


def keep_pwn_senses(
    pwn_senses: Iterable[PwnSense],
    sense_selection: SenseSelection,
    jwn_synsets: set[str],
) -> tuple[Sense, ...]:
    """Keep the PWN senses of one sense selection.

    Parameters
    ----------
    pwn_senses
        Every PWN sense.
    sense_selection
        "all", "first" or "shared".
    jwn_synsets
        The synsets of jwn/all's senses (used by "shared").

    Returns
    -------
    tuple[Sense, ...]
        The senses kept, sorted by part of speech, lemma and synset.

    Raises
    ------
    ValueError
        If PWN has no such sense selection.
    """
    kept = []
    for pwn_sense in pwn_senses:
        if sense_selection == "all":
            is_kept = True
        elif sense_selection == "first":
            is_kept = pwn_sense.is_first
        elif sense_selection == "shared":
            is_kept = pwn_sense.synset in jwn_synsets
        else:
            message = f"PWN has no sense selection {sense_selection!r}"
            raise ValueError(message)
        if is_kept:
            kept.append(Sense(Node(pwn_sense.lemma, pwn_sense.pos), pwn_sense.synset))
    kept.sort(key=get_sense_sort_key)
    return tuple(kept)


def keep_jwn_senses(
    jwn_senses: Iterable[JwnSense], sense_selection: SenseSelection
) -> tuple[Sense, ...]:
    """Keep the JWN senses of one sense selection.

    Parameters
    ----------
    jwn_senses
        Every JWN sense.
    sense_selection
        "all" or "checked".

    Returns
    -------
    tuple[Sense, ...]
        The senses kept, sorted by part of speech, lemma and synset.

    Raises
    ------
    ValueError
        If JWN has no such sense selection.
    """
    if sense_selection not in ("all", "checked"):
        message = f"JWN has no sense selection {sense_selection!r}"
        raise ValueError(message)
    kept = []
    for jwn_sense in jwn_senses:
        if sense_selection == "all" or jwn_sense.is_checked:
            kept.append(Sense(Node(jwn_sense.lemma, jwn_sense.pos), jwn_sense.synset))
    kept.sort(key=get_sense_sort_key)
    return tuple(kept)


def list_nodes(senses: Iterable[Sense]) -> tuple[Node, ...]:
    """List the headwords of some senses: the nodes of their graph (graph-1).

    Parameters
    ----------
    senses
        A graph's senses.

    Returns
    -------
    tuple[Node, ...]
        Each headword once, sorted by part of speech and lemma.
    """
    nodes = {sense.node for sense in senses}
    return tuple(sorted(nodes, key=get_node_sort_key))


def list_synsets(senses: Iterable[Sense]) -> set[str]:
    """Collect the synsets of some senses.

    Parameters
    ----------
    senses
        A graph's senses.

    Returns
    -------
    set[str]
        Their synset names.
    """
    return {sense.synset for sense in senses}
