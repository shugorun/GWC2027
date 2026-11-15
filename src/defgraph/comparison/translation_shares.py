"""Grounding shares and translation shares from snapshots and exact components.

Nothing here reads or writes a file (docs/comparison.md §2). The
grounding sets of a graph are drawn independently in each strongly
connected component, so the probability that a set holds none of a node's
translations is the product, over the target's components, of the
probability that the component's set holds none of those in it. In the
Core this is the share of snapshots that hold none of them, counted in
each batch so that the batches can be resampled; in every other component
it is computed exactly. The translation share is one minus the product.

Snapshots are given as numpy.packbits rows, one per snapshot, bit i set
when node i of the Core (as index_graph numbers it) is in the set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import numpy.typing as npt

from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, IndexedGraph, Node
from defgraph.grounding.checks import check_set_probabilities
from defgraph.grounding.exact import (
    find_node_shares,
    find_probability_of_none,
    find_set_probabilities,
)


@dataclass(frozen=True, slots=True)
class ExactComponent:
    """A component other than the Core, with the exact probability of each set.

    set_probabilities maps each minimal grounding set, as bits of the node
    numbers of indexed, to its probability.
    """

    indexed: IndexedGraph
    set_probabilities: dict[int, Fraction]


def unpack_rows(
    packed: npt.NDArray[np.uint8], node_count: int
) -> npt.NDArray[np.bool_]:
    """Return one row per snapshot, True for each node in its set.

    Parameters
    ----------
    packed
        One run's snapshots as packed bits.
    node_count
        The number of nodes of the Core.

    Returns
    -------
    numpy.ndarray
        snapshot_count rows of node_count flags.
    """
    return np.unpackbits(packed, axis=1)[:, :node_count].astype(np.bool_)


def find_batch_means(
    rows: npt.NDArray[np.bool_], batch_count: int
) -> npt.NDArray[np.float64]:
    """Return the mean of each column in each of batch_count equal batches of rows.

    Parameters
    ----------
    rows
        One row per snapshot, in the order they were taken.
    batch_count
        The number of batches; it must divide the number of rows.

    Returns
    -------
    numpy.ndarray
        One row per batch, in order.

    Raises
    ------
    ValueError
        If the rows cannot be cut into equal batches.
    """
    if batch_count < 1 or rows.shape[0] % batch_count != 0:
        message = f"{rows.shape[0]} snapshots do not make {batch_count} batches"
        raise ValueError(message)
    batch_means = []
    for batch in np.split(rows, batch_count):
        batch_means.append(batch.mean(axis=0))
    return np.array(batch_means, dtype=np.float64)


def find_core_share_batches(
    packed_runs: Sequence[npt.NDArray[np.uint8]], node_count: int, batch_count: int
) -> list[npt.NDArray[np.float64]]:
    """Return every Core node's grounding share in each batch of each run.

    Parameters
    ----------
    packed_runs
        The snapshots of each run (Markov chain or group of draws).
    node_count
        The number of nodes of the Core.
    batch_count
        The number of batches per run.

    Returns
    -------
    list[numpy.ndarray]
        For each run, one row per batch and one column per Core node.
    """
    batches = []
    for packed in packed_runs:
        batches.append(find_batch_means(unpack_rows(packed, node_count), batch_count))
    return batches


def find_core_none_batches(
    packed_runs: Sequence[npt.NDArray[np.uint8]],
    node_count: int,
    translation_numbers: Sequence[Sequence[int]],
    batch_count: int,
) -> list[npt.NDArray[np.float64]]:
    """Return the share of each batch's sets holding none of a node's translations.

    Parameters
    ----------
    packed_runs
        The snapshots of the target Core, run by run.
    node_count
        The number of nodes of the target Core.
    translation_numbers
        For each source node, the Core numbers of its translations that
        lie in the target Core (an empty list when none does).
    batch_count
        The number of batches per run.

    Returns
    -------
    list[numpy.ndarray]
        For each run, one row per batch and one column per source node: the
        share of the batch's snapshots whose set holds none of the node's
        translations in the Core (1 when it has none there).
    """
    batches = []
    for packed in packed_runs:
        in_set = unpack_rows(packed, node_count)
        holds_none = np.ones((in_set.shape[0], len(translation_numbers)), np.bool_)
        for column, numbers in enumerate(translation_numbers):
            if numbers:
                holds_none[:, column] = ~in_set[:, list(numbers)].any(axis=1)
        batches.append(find_batch_means(holds_none, batch_count))
    return batches


def find_exact_components(
    components: Sequence[DefinitionGraph], size_penalty: int | None
) -> list[ExactComponent]:
    """Compute the set probabilities of every component other than the Core.

    Each result is checked with check_set_probabilities before it is used.

    Parameters
    ----------
    components
        The strongly connected components with a cycle, other than the Core.
    size_penalty
        The size penalty, or None for the random-order share.

    Returns
    -------
    list[ExactComponent]
        One per component, in the order given.
    """
    exact_components = []
    for component in components:
        indexed = index_graph(component)
        probabilities = find_set_probabilities(indexed, size_penalty)
        check_set_probabilities(indexed, probabilities)
        exact_components.append(ExactComponent(indexed, probabilities))
    return exact_components


def find_exact_shares(
    exact_components: Sequence[ExactComponent],
) -> dict[Node, Fraction]:
    """Return the exact grounding share of every node of the given components.

    Parameters
    ----------
    exact_components
        Components with their set probabilities.

    Returns
    -------
    dict[Node, Fraction]
        Each node's grounding share.
    """
    shares = {}
    for component in exact_components:
        node_count = len(component.indexed.nodes)
        node_shares = find_node_shares(node_count, component.set_probabilities)
        for number, node in enumerate(component.indexed.nodes):
            shares[node] = node_shares[number]
    return shares


def find_exact_none(
    exact_components: Sequence[ExactComponent],
    translations: Sequence[Sequence[Node]],
) -> list[Fraction]:
    """Return each source node's chance that no other component holds a translation.

    Parameters
    ----------
    exact_components
        The target's components other than the Core, with their set
        probabilities.
    translations
        The translations of each source node.

    Returns
    -------
    list[Fraction]
        For each source node, the product over the components that hold one
        of its translations of the probability that the component's set
        holds none of them; 1 when no such component holds one.
    """
    place_by_node: dict[Node, tuple[int, int]] = {}
    for component_number, component in enumerate(exact_components):
        for number, node in enumerate(component.indexed.nodes):
            place_by_node[node] = (component_number, number)
    none_probabilities = []
    for node_translations in translations:
        numbers_by_component: dict[int, list[int]] = {}
        for translation in node_translations:
            if translation in place_by_node:
                component_number, number = place_by_node[translation]
                numbers_by_component.setdefault(component_number, []).append(number)
        probability = Fraction(1)
        for component_number, numbers in sorted(numbers_by_component.items()):
            probabilities = exact_components[component_number].set_probabilities
            probability *= find_probability_of_none(numbers, probabilities)
        none_probabilities.append(probability)
    return none_probabilities


def find_translation_shares(
    core_none: npt.NDArray[np.float64], exact_none: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Combine the Core part and the exact part into translation shares.

    Parameters
    ----------
    core_none
        For each source node, the share of the target Core's sets that hold
        none of its translations.
    exact_none
        For each source node, the probability that no other component's
        set holds one of its translations.

    Returns
    -------
    numpy.ndarray
        1 - core_none * exact_none for each source node.
    """
    return 1.0 - core_none * exact_none
