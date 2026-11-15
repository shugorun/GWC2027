"""Which nodes the range of senses can move, for the check of the normalization.

Nothing here reads or writes a file (docs/comparison.md §7). pwn/shared/L1
keeps the PWN senses whose synset JWN also has (the shared synsets);
pwn/all/L1 keeps every PWN sense. The check restricts the comparison from
pwn/all/L1 to pwn/shared/L1 to the nodes all of whose senses lie in shared
synsets: by synsets and by the same headword they then have the same
senses on both sides.

A restricted analysis keeps only these nodes and makes its bands and cells
among them (directions.prepare_analysis).
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

from defgraph.comparison.analysis import (
    find_grounding_shares,
    find_monte_carlo_errors,
)
from defgraph.comparison.directions import (
    Direction,
    make_source_shares,
    prepare_analysis,
    select_positions,
)
from defgraph.comparison.resampling import find_unit_mean
from defgraph.comparison.self_comparison import (
    PointMeasures,
    find_self_monte_carlo_error,
    measure_prepared_analysis,
)
from defgraph.graph.types import Node, Sense


@dataclass(frozen=True, slots=True)
class RestrictedMeasures:
    """One analysis over a restricted set of source nodes.

    monte_carlo_error is None when the index is not defined in every
    resample.
    """

    source_node_count: int
    cell_count: int
    measures: PointMeasures
    monte_carlo_error: float | None


@dataclass(frozen=True, slots=True)
class OutsideSenseCounts:
    """How many source nodes have a sense outside the shared synsets.

    The cycle nodes of the source, those of them with a sense outside the
    shared synsets and those with only such senses; the nodes the direction
    keeps (with a translation), those of them that translate to their own
    headword, and those with a sense outside; the share of the kept nodes'
    grounding shares held by the latter, and the same share among all
    cycle nodes.
    """

    cycle_node_count: int
    outside_node_count: int
    only_outside_node_count: int
    kept_node_count: int
    kept_own_headword_count: int
    kept_outside_node_count: int
    kept_outside_grounding_share: float
    outside_grounding_share: float


def find_synsets(senses: Iterable[Sense]) -> frozenset[str]:
    """Return the synsets of some senses.

    Parameters
    ----------
    senses
        The senses of a graph.

    Returns
    -------
    frozenset[str]
        Every synset that one of them is in.
    """
    synsets = set()
    for sense in senses:
        synsets.add(sense.synset)
    return frozenset(synsets)


def find_outside_nodes(
    senses: Iterable[Sense], shared_synsets: frozenset[str]
) -> tuple[frozenset[Node], frozenset[Node]]:
    """Split the nodes by where their senses lie.

    Parameters
    ----------
    senses
        The senses of a graph (pwn/all/L1).
    shared_synsets
        The synsets of pwn/shared/L1.

    Returns
    -------
    tuple[frozenset[Node], frozenset[Node]]
        The nodes with a sense outside the shared synsets, and the nodes
        with a sense inside them; a node can be in both.
    """
    outside_nodes = set()
    inside_nodes = set()
    for sense in senses:
        if sense.synset in shared_synsets:
            inside_nodes.add(sense.node)
        else:
            outside_nodes.add(sense.node)
    return frozenset(outside_nodes), frozenset(inside_nodes)


def find_kept_nodes(direction: Direction, kind: str) -> frozenset[Node]:
    """Return the source nodes an analysis keeps in one direction.

    Parameters
    ----------
    direction
        The direction.
    kind
        The analysis kind.

    Returns
    -------
    frozenset[Node]
        The kept nodes (with a translation, or one in the target Core for
        core_only).
    """
    prepared = prepare_analysis(direction, kind, 1)
    kept_nodes = set()
    for position in prepared.kept:
        kept_nodes.add(direction.source.cycle_nodes[position])
    return frozenset(kept_nodes)


def measure_restricted(
    direction: Direction,
    analysis: tuple[str, int],
    allowed_nodes: frozenset[Node] | None,
    resample_count: int,
    generator: random.Random,
) -> RestrictedMeasures:
    """Run one analysis over the allowed source nodes, with its Monte Carlo error.

    Parameters
    ----------
    direction
        The direction; when its source and target are the same language
        (a self comparison), each resample uses one draw on both sides.
    analysis
        (analysis kind, number of bands).
    allowed_nodes
        The source nodes to keep, among which bands and cells are made;
        None keeps the analysis's own.
    resample_count
        The number of resamples of the Monte Carlo error, at least 2.
    generator
        The random generator of the resampling.

    Returns
    -------
    RestrictedMeasures
        The counts, the point measures and the Monte Carlo error.
    """
    kind, band_count = analysis
    prepared = prepare_analysis(direction, kind, band_count, allowed_nodes)
    if direction.source is direction.target:
        error = find_self_monte_carlo_error(
            prepared.source, prepared.target, prepared.cells, resample_count, generator
        )
    else:
        errors = find_monte_carlo_errors(
            prepared.source, prepared.target, prepared.cells, resample_count, generator
        )
        error = errors.preservation_index
    return RestrictedMeasures(
        source_node_count=len(prepared.kept),
        cell_count=len(prepared.cells),
        measures=measure_prepared_analysis(prepared),
        monte_carlo_error=error,
    )


def count_outside_senses(
    direction: Direction, outside_nodes: frozenset[Node], inside_nodes: frozenset[Node]
) -> OutsideSenseCounts:
    """Count the source nodes with senses outside the shared synsets.

    Parameters
    ----------
    direction
        The direction from pwn/all/L1 by synsets.
    outside_nodes
        The nodes with a sense outside the shared synsets.
    inside_nodes
        The nodes with a sense inside them.

    Returns
    -------
    OutsideSenseCounts
        The counts among the cycle nodes and the nodes main_cells keeps,
        and the shares of the grounding shares, from all batches.
    """
    cycle_nodes = direction.source.cycle_nodes
    source = make_source_shares(direction, range(len(cycle_nodes)))
    shares = find_grounding_shares(source, find_unit_mean(source.core_units)).tolist()
    _, kept = select_positions(direction, "main_cells")
    kept_positions = set(kept)
    outside_positions = []
    only_outside_count = 0
    for position, node in enumerate(cycle_nodes):
        if node in outside_nodes:
            outside_positions.append(position)
            only_outside_count += node not in inside_nodes
    kept_outside_positions = []
    for position in outside_positions:
        if position in kept_positions:
            kept_outside_positions.append(position)
    own_headword_count = 0
    for position in kept:
        own_headword_count += cycle_nodes[position] in direction.translations[position]
    every_position = range(len(cycle_nodes))
    return OutsideSenseCounts(
        cycle_node_count=len(cycle_nodes),
        outside_node_count=len(outside_positions),
        only_outside_node_count=only_outside_count,
        kept_node_count=len(kept),
        kept_own_headword_count=own_headword_count,
        kept_outside_node_count=len(kept_outside_positions),
        kept_outside_grounding_share=_add_shares(shares, kept_outside_positions)
        / _add_shares(shares, kept),
        outside_grounding_share=_add_shares(shares, outside_positions)
        / _add_shares(shares, every_position),
    )


def _add_shares(shares: list[float], positions: Iterable[int]) -> float:
    """Return the sum of the shares at the given positions."""
    total = 0.0
    for position in positions:
        total += shares[position]
    return total
