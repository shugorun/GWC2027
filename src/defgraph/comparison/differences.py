"""Normalized preservation indexes, and differences of two comparisons from one source.

Nothing here reads or writes a file (docs/comparison.md §6). A
normalized preservation index divides a comparison's preservation index
by the index of the self comparison of its target graph, made with the
same analysis and number of bands; by the same headword the divisor is 1.

Two comparisons from the same source graph are compared over their common
source nodes: the nodes both analyses keep. Each comparison makes its
bands and cells among these nodes, as an analysis makes them among its
own. The difference interval resamples the common source nodes with
replacement, the same draw for both comparisons; a drawn node keeps its
shuffle cell, and the grounding shares, translation shares and the
divisors stay fixed. A node drawn twice counts twice, in its cell too.
Each comparison of a pair also gets the p-value of its own shuffles over
the common source nodes, with its bands and cells made among them.

Beside the analyses of the self comparison, the pairs are compared by one
more, source_core: the common source nodes of main_cells that lie in the
source graph's Core, compared as main_cells compares them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from defgraph.comparison.analysis import (
    find_point_shares,
    is_index_defined,
    measure_overlap,
)
from defgraph.comparison.cell_descriptions import ContributionGroup, group_contributions
from defgraph.comparison.directions import (
    MAIN_COMPARISON,
    PWN_HEADWORD_TRANSLATION,
    SAME_HEADWORD_TRANSLATION,
    SYNSET_TRANSLATION,
    WIKTIONARY_JWN,
    WIKTIONARY_SHARED,
    WIKTIONARY_SHARED_SYNSETS,
    Direction,
    PreparedAnalysis,
    find_direction_graphs,
    prepare_analysis,
    select_positions,
)
from defgraph.comparison.overlap import find_preservation_index
from defgraph.comparison.self_comparison import SELF_ANALYSES
from defgraph.graph.types import GraphId, Node

# The percentiles of the difference interval.
INTERVAL_PERCENTILES = (2.5, 97.5)
# Resampled differences need at least two values for an interval.
MIN_RESAMPLE_COUNT = 2
# The divisors of the difference before division.
NO_DIVISORS = (1.0, 1.0)
# The pairs of comparisons from one source whose difference is measured,
# each as (comparison, direction) twice: from JWN, its translation source
# PWN against the independently written Wiktionary; from PWN, the
# translated JWN against Wiktionary, by the same headword and through PWN
# synsets; from Wiktionary, PWN, written in the same language, against
# JWN, translated from PWN, both through the PWN synsets of the same
# headword.
DIFFERENCE_PAIRS = {
    "jwn": ((MAIN_COMPARISON, "jwn_to_pwn"), (WIKTIONARY_JWN, "jwn_to_wkt")),
    "pwn_same_headword": (
        (MAIN_COMPARISON, "pwn_to_jwn"),
        (WIKTIONARY_SHARED, "pwn_to_wkt"),
    ),
    "pwn_synsets": (
        (MAIN_COMPARISON, "pwn_to_jwn"),
        (WIKTIONARY_SHARED_SYNSETS, "pwn_to_wkt"),
    ),
    "wkt": (
        (WIKTIONARY_SHARED_SYNSETS, "wkt_to_pwn"),
        (WIKTIONARY_JWN, "wkt_to_jwn"),
    ),
}
# The common source nodes of main_cells that lie in the source Core,
# compared as main_cells compares them: the translations still count over
# the whole target graph, the bands and cells are made among the kept
# nodes, and the divisor is the self comparison of main_cells. core_only
# also counts only the translations in the target Core, so the two
# separate the source nodes of the smaller components from the
# translations that lie outside the target Core.
SOURCE_CORE = "source_core"
MAIN_CELLS = "main_cells"
# The analyses of the differences: those of the self comparison, then
# source_core in the bands of the main analysis.
DIFFERENCE_ANALYSES = (*SELF_ANALYSES, (SOURCE_CORE, 5))


@dataclass(frozen=True, slots=True)
class NodeShares:
    """The grounding share, translation share and cell of each common source node.

    The arrays follow the order of the nodes in the source graph's
    nodes.tsv; cell_numbers[i] is the number of node i's shuffle cell.
    """

    nodes: tuple[Node, ...]
    grounding_shares: npt.NDArray[np.float64]
    translation_shares: npt.NDArray[np.float64]
    cell_numbers: npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class DifferenceMeasures:
    """Two comparisons from one source over their common source nodes.

    preservation_indexes and self_indexes hold the first comparison's
    value, then the second's; a self index is 1.0 by the same headword.
    Each interval is (2.5th percentile, 97.5th percentile). A value is
    None when an index it needs is not defined, an interval when an index
    is not defined in some resample.
    """

    common_source_node_count: int
    preservation_indexes: tuple[float | None, float | None]
    self_indexes: tuple[float | None, float | None]
    normalized_difference: float | None
    normalized_interval: tuple[float, float] | None
    difference: float | None
    interval: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class NormalizedRow:
    """One analysis of one comparison with the indexes that divide it.

    target_self_index and source_self_index are the indexes of the
    target's and the source's self comparison (1.0 by the same headword),
    None when not defined; so is preservation_index.
    """

    comparison: str
    direction: str
    analysis: str
    band_count: int
    source_node_count: int
    preservation_index: float | None
    target_self_index: float | None
    source_self_index: float | None


@dataclass(frozen=True, slots=True)
class DifferenceRow:
    """The difference of one pair of comparisons for one analysis.

    comparisons holds the (comparison, direction) of the first and of the
    second.
    """

    pair: str
    analysis: str
    band_count: int
    comparisons: tuple[tuple[str, str], tuple[str, str]]
    measures: DifferenceMeasures


@dataclass(frozen=True, slots=True)
class ContributionsRow:
    """The contributions of one direction over the nodes of its pair, by group.

    node_count and grounding_share_total are those of all the nodes kept;
    groups follow cell_descriptions.group_contributions.
    """

    pair: str
    analysis: str
    band_count: int
    comparison: str
    direction: str
    node_count: int
    grounding_share_total: float
    groups: list[ContributionGroup]


@dataclass(frozen=True, slots=True)
class PValueRow:
    """The p-value of one direction over the common source nodes of its pair."""

    pair: str
    analysis: str
    band_count: int
    comparison: str
    direction: str
    source_node_count: int
    p_value: float


def list_pair_graphs() -> list[GraphId]:
    """Return every graph of the pairs of DIFFERENCE_PAIRS, each once.

    Returns
    -------
    list[GraphId]
        The source and the target graph of each direction of each pair,
        in that order, without repeats.
    """
    every_graph: list[GraphId] = []
    for comparisons in DIFFERENCE_PAIRS.values():
        for comparison, direction_name in comparisons:
            every_graph += find_direction_graphs(comparison, direction_name)
    graph_ids: list[GraphId] = []
    for graph_id in every_graph:
        if graph_id not in graph_ids:
            graph_ids.append(graph_id)
    return graph_ids


def find_self_rule(translation_kind: str, graph_id: GraphId) -> str | None:
    """Return the rule of the self comparison that divides an index into a graph.

    Parameters
    ----------
    translation_kind
        The comparison's rule of translation (directions.TRANSLATION_KINDS).
    graph_id
        The graph whose self comparison divides: the comparison's target.

    Returns
    -------
    str | None
        The rule of self_comparison.list_self_translation_kinds that
        matches: through PWN headwords for a Wiktionary graph, otherwise by
        synsets; None by the same headword, whose divisor is 1.

    Raises
    ------
    ValueError
        If the rule of translation is unknown.
    """
    if translation_kind == SAME_HEADWORD_TRANSLATION:
        return None
    if translation_kind not in (SYNSET_TRANSLATION, PWN_HEADWORD_TRANSLATION):
        message = f"unknown kind of translation: {translation_kind!r}"
        raise ValueError(message)
    if graph_id.dictionary == "wkt":
        return PWN_HEADWORD_TRANSLATION
    return SYNSET_TRANSLATION


def normalize_index(index: float | None, self_index: float | None) -> float | None:
    """Return a preservation index divided by its self comparison's.

    Parameters
    ----------
    index
        The comparison's preservation index, None when not defined.
    self_index
        The self comparison's index, 1.0 by the same headword.

    Returns
    -------
    float | None
        index / self_index, or None when either is not defined.

    Raises
    ------
    ValueError
        If the self comparison's index is not above 0, so that dividing
        would not say how far the graph agrees with itself.
    """
    if index is None or self_index is None:
        return None
    if self_index <= 0:
        message = f"a self comparison's index of {self_index} cannot divide"
        raise ValueError(message)
    return index / self_index


def find_common_source_nodes(
    first: Direction, second: Direction, kind: str
) -> frozenset[Node]:
    """Return the source nodes that one analysis keeps in both directions.

    Parameters
    ----------
    first
        One direction.
    second
        The other direction, from the same source graph.
    kind
        The analysis kind (directions.ANALYSIS_KINDS).

    Returns
    -------
    frozenset[Node]
        The nodes kept by the analysis in both directions: with a
        translation in both targets (for core_only, in both target Cores).

    Raises
    ------
    ValueError
        If the two directions start from different graphs.
    """
    if first.source.graph.graph_id != second.source.graph.graph_id:
        message = f"{first.name} and {second.name} start from different graphs"
        raise ValueError(message)
    kept_nodes = []
    for direction in (first, second):
        _, kept = select_positions(direction, kind)
        nodes = set()
        for position in kept:
            nodes.add(direction.source.cycle_nodes[position])
        kept_nodes.append(nodes)
    return frozenset(kept_nodes[0] & kept_nodes[1])


def find_measured_analysis(analysis: tuple[str, int]) -> tuple[str, int]:
    """Return the analysis whose rules a pair's analysis follows.

    Parameters
    ----------
    analysis
        (analysis kind, number of bands): one of DIFFERENCE_ANALYSES.

    Returns
    -------
    tuple[str, int]
        (main_cells, the same bands) for source_core, whose translations,
        bands, cells and divisor are those of main_cells; any other
        analysis itself.
    """
    kind, band_count = analysis
    if kind == SOURCE_CORE:
        return MAIN_CELLS, band_count
    return analysis


def find_pair_nodes(
    directions: tuple[Direction, Direction], analysis: tuple[str, int]
) -> frozenset[Node]:
    """Return the source nodes over which a pair is compared by one analysis.

    Parameters
    ----------
    directions
        The first comparison's direction and the second's, from the same
        source graph.
    analysis
        (analysis kind, number of bands): one of DIFFERENCE_ANALYSES.

    Returns
    -------
    frozenset[Node]
        The common source nodes of the analysis; for source_core, those of
        main_cells that lie in the source graph's Core. An unknown analysis
        kind, or directions from different graphs, stop the run
        (find_common_source_nodes).
    """
    kind = find_measured_analysis(analysis)[0]
    common_nodes = find_common_source_nodes(directions[0], directions[1], kind)
    if analysis[0] != SOURCE_CORE:
        return common_nodes
    return frozenset(common_nodes.intersection(directions[0].source.core_numbers))


def find_node_shares(
    direction: Direction,
    analysis: tuple[str, int],
    allowed_nodes: frozenset[Node] | None,
) -> NodeShares:
    """Return the shares and cells of an analysis's nodes, from all batches.

    Parameters
    ----------
    direction
        The direction.
    analysis
        (analysis kind, number of bands).
    allowed_nodes
        The nodes to keep, among which bands and cells are made
        (directions.prepare_analysis); None keeps the analysis's own.

    Returns
    -------
    NodeShares
        Each kept node's grounding share, translation share and cell.
    """
    kind, band_count = analysis
    prepared = prepare_analysis(direction, kind, band_count, allowed_nodes)
    grounding_shares, translation_shares = find_point_shares(
        prepared.source, prepared.target
    )
    nodes = []
    for position in prepared.kept:
        nodes.append(direction.source.cycle_nodes[position])
    return NodeShares(
        nodes=tuple(nodes),
        grounding_shares=grounding_shares,
        translation_shares=translation_shares,
        cell_numbers=number_cells(prepared),
    )


def number_cells(prepared: PreparedAnalysis) -> npt.NDArray[np.int64]:
    """Return the number of each kept node's cell, cells numbered in order.

    Parameters
    ----------
    prepared
        An analysis's nodes and cells.

    Returns
    -------
    numpy.ndarray
        For each kept node, the position of its cell in prepared.cells.
    """
    cell_numbers = np.zeros(len(prepared.kept), dtype=np.int64)
    for cell_number, positions in enumerate(prepared.cells):
        for position in positions:
            cell_numbers[position] = cell_number
    return cell_numbers


def find_cell_index(
    grounding_shares: npt.NDArray[np.float64],
    translation_shares: npt.NDArray[np.float64],
    cell_numbers: npt.NDArray[np.int64],
) -> float | None:
    """Return the preservation index of nodes given with their cell numbers.

    The same as the index of overlap.py with cells as lists of positions;
    a node may appear more than once, as in a resample.

    Parameters
    ----------
    grounding_shares
        The grounding share of each node.
    translation_shares
        The translation share of each node.
    cell_numbers
        The number of each node's cell, from 0.

    Returns
    -------
    float | None
        The index, or None when no shuffle can rise above the mean or the
        grounding shares add up to 0.

    """
    total = float(grounding_shares.sum())
    # Without grounding shares there is no overlap to measure, as when a
    # resample draws only nodes whose share is 0.
    if total <= 0:
        return None
    overlap = float(grounding_shares @ translation_shares) / total
    cell_count = int(cell_numbers.max()) + 1
    cell_grounding = np.bincount(cell_numbers, grounding_shares, cell_count)
    cell_translation = np.bincount(cell_numbers, translation_shares, cell_count)
    cell_sizes = np.bincount(cell_numbers, minlength=cell_count)
    filled = cell_sizes > 0
    cell_means = cell_grounding[filled] * cell_translation[filled] / cell_sizes[filled]
    shuffle_mean = float(cell_means.sum()) / total
    # Sorting by cell, then by share, lines up each cell's grounding shares
    # and translation shares in the same order (the largest overlap).
    grounding_order = np.lexsort((grounding_shares, cell_numbers))
    translation_order = np.lexsort((translation_shares, cell_numbers))
    sorted_products = (
        grounding_shares[grounding_order] @ translation_shares[translation_order]
    )
    largest = float(sorted_products) / total
    if not is_index_defined(shuffle_mean, largest):
        return None
    return find_preservation_index(overlap, shuffle_mean, largest)


def resample_index_pairs(
    first: NodeShares,
    second: NodeShares,
    resample_count: int,
    generator: random.Random,
) -> list[tuple[float | None, float | None]]:
    """Draw the common source nodes again and return both indexes of each draw.

    Parameters
    ----------
    first
        One comparison's shares and cells over the common source nodes.
    second
        The other comparison's, over the same nodes in the same order.
    resample_count
        The number of resamples, at least 2.
    generator
        The random generator of the resampling.

    Returns
    -------
    list[tuple[float | None, float | None]]
        For each resample, the first and the second comparison's index,
        None where it is not defined.

    Raises
    ------
    ValueError
        If the two hold different nodes, no node, or resample_count is
        below 2.
    """
    if first.nodes != second.nodes:
        message = "the two comparisons hold different nodes"
        raise ValueError(message)
    if not first.nodes:
        message = "the two comparisons have no common source node"
        raise ValueError(message)
    if resample_count < MIN_RESAMPLE_COUNT:
        message = f"at least 2 resamples are needed, not {resample_count}"
        raise ValueError(message)
    node_count = len(first.nodes)
    positions = range(node_count)
    index_pairs = []
    for _ in range(resample_count):
        drawn = np.array(generator.choices(positions, k=node_count), dtype=np.int64)
        first_index = find_cell_index(
            first.grounding_shares[drawn],
            first.translation_shares[drawn],
            first.cell_numbers[drawn],
        )
        second_index = find_cell_index(
            second.grounding_shares[drawn],
            second.translation_shares[drawn],
            second.cell_numbers[drawn],
        )
        index_pairs.append((first_index, second_index))
    return index_pairs


def subtract_indexes(
    indexes: tuple[float | None, float | None],
    divisors: tuple[float | None, float | None],
) -> float | None:
    """Return the first index over its divisor minus the second over its own.

    Parameters
    ----------
    indexes
        The first and the second index, None when not defined.
    divisors
        Their divisors: the self comparisons' indexes, or 1.0 and 1.0 for
        the difference before division; None when not defined.

    Returns
    -------
    float | None
        The difference, or None when an index or a divisor is not defined.
    """
    first = normalize_index(indexes[0], divisors[0])
    second = normalize_index(indexes[1], divisors[1])
    if first is None or second is None:
        return None
    return first - second


def find_interval(values: list[float | None]) -> tuple[float, float] | None:
    """Return the 2.5th and 97.5th percentiles of resampled values.

    Parameters
    ----------
    values
        The resampled values, at least 2; None where a value is not
        defined.

    Returns
    -------
    tuple[float, float] | None
        The percentiles, with numpy's linear interpolation between values,
        or None when a value is not defined in some resample.

    Raises
    ------
    ValueError
        If there are fewer than 2 values.
    """
    if len(values) < MIN_RESAMPLE_COUNT:
        message = f"an interval needs at least 2 values, not {len(values)}"
        raise ValueError(message)
    defined_values = []
    for value in values:
        if value is None:
            return None
        defined_values.append(value)
    low, high = np.percentile(np.array(defined_values), INTERVAL_PERCENTILES)
    return float(low), float(high)


def measure_difference(
    directions: tuple[Direction, Direction],
    analysis: tuple[str, int],
    self_indexes: tuple[float | None, float | None],
    resample_count: int,
    generator: random.Random,
) -> DifferenceMeasures:
    """Compare two comparisons from one source over their common source nodes.

    Parameters
    ----------
    directions
        The first comparison's direction and the second's, from the same
        source graph.
    analysis
        (analysis kind, number of bands): one of DIFFERENCE_ANALYSES; each
        comparison makes its bands and cells among the pair's nodes
        (find_pair_nodes).
    self_indexes
        The index of each target graph's self comparison for the measured
        analysis (find_measured_analysis; 1.0 by the same headword), None
        when not defined.
    resample_count
        The number of resamples of the difference interval, at least 2.
    generator
        The random generator of the resampling.

    Returns
    -------
    DifferenceMeasures
        Both indexes, the normalized and the raw difference and their
        intervals.
    """
    common_nodes = find_pair_nodes(directions, analysis)
    measured = find_measured_analysis(analysis)
    first = find_node_shares(directions[0], measured, common_nodes)
    second = find_node_shares(directions[1], measured, common_nodes)
    return compare_node_shares((first, second), self_indexes, resample_count, generator)


def compare_node_shares(
    shares: tuple[NodeShares, NodeShares],
    self_indexes: tuple[float | None, float | None],
    resample_count: int,
    generator: random.Random,
) -> DifferenceMeasures:
    """Return both indexes, both differences and their intervals.

    Parameters
    ----------
    shares
        The first and the second comparison's shares and cells over the
        same nodes.
    self_indexes
        The divisor of each comparison's index (1.0 by the same headword,
        or to compare the indexes before division); None when the self
        comparison's index is not defined.
    resample_count
        The number of resamples, at least 2.
    generator
        The random generator of the resampling.

    Returns
    -------
    DifferenceMeasures
        The normalized difference (first index / first divisor - second
        index / second divisor) and the raw difference (first - second),
        each with its interval over the same resamples; None where an
        index is not defined.
    """
    first, second = shares
    first_index = find_cell_index(
        first.grounding_shares, first.translation_shares, first.cell_numbers
    )
    second_index = find_cell_index(
        second.grounding_shares, second.translation_shares, second.cell_numbers
    )
    indexes = (first_index, second_index)
    normalized_differences = []
    differences = []
    for index_pair in resample_index_pairs(first, second, resample_count, generator):
        normalized_differences.append(subtract_indexes(index_pair, self_indexes))
        differences.append(subtract_indexes(index_pair, NO_DIVISORS))
    return DifferenceMeasures(
        common_source_node_count=len(first.nodes),
        preservation_indexes=indexes,
        self_indexes=self_indexes,
        normalized_difference=subtract_indexes(indexes, self_indexes),
        normalized_interval=find_interval(normalized_differences),
        difference=subtract_indexes(indexes, NO_DIVISORS),
        interval=find_interval(differences),
    )


def find_p_value_over_nodes(
    direction: Direction,
    analysis: tuple[str, int],
    nodes: frozenset[Node],
    shuffle_count: int,
    generator: random.Random,
) -> tuple[int, float]:
    """Return the p-value of one direction over the given source nodes.

    Parameters
    ----------
    direction
        The direction.
    analysis
        (analysis kind, number of bands); the bands and cells are made
        among the given nodes.
    nodes
        The common source nodes of the direction's pair.
    shuffle_count
        The number of shuffles.
    generator
        The random generator of the shuffles.

    Returns
    -------
    tuple[int, float]
        The number of source nodes kept, and the p-value of the shuffle
        test of the overlap (analysis.measure_overlap).
    """
    prepared = prepare_analysis(direction, analysis[0], analysis[1], nodes)
    grounding_shares, translation_shares = find_point_shares(
        prepared.source, prepared.target
    )
    measures = measure_overlap(
        grounding_shares, translation_shares, prepared.cells, shuffle_count, generator
    )
    return len(prepared.kept), measures.p_value


def find_pair_p_values(
    named_pair: tuple[str, tuple[tuple[str, str], tuple[str, str]]],
    directions: tuple[Direction, Direction],
    analysis: tuple[str, int],
    shuffle_count: int,
    generators: tuple[random.Random, random.Random],
) -> list[PValueRow]:
    """Return the p-value of both directions of a pair over its common source nodes.

    Parameters
    ----------
    named_pair
        The pair's name, and its first and second (comparison, direction).
    directions
        The first and the second direction, from the same source graph.
    analysis
        (analysis kind, number of bands): one of DIFFERENCE_ANALYSES; each
        direction makes its bands and cells among the pair's nodes
        (find_pair_nodes).
    shuffle_count
        The number of shuffles of each p-value.
    generators
        The random generator of the first direction's shuffles, then of
        the second's.

    Returns
    -------
    list[PValueRow]
        The first direction's row, then the second's.
    """
    pair, comparisons = named_pair
    common_nodes = find_pair_nodes(directions, analysis)
    measured = find_measured_analysis(analysis)
    rows = []
    for side in range(2):
        comparison, direction_name = comparisons[side]
        node_count, p_value = find_p_value_over_nodes(
            directions[side], measured, common_nodes, shuffle_count, generators[side]
        )
        rows.append(
            PValueRow(
                pair=pair,
                analysis=analysis[0],
                band_count=analysis[1],
                comparison=comparison,
                direction=direction_name,
                source_node_count=node_count,
                p_value=p_value,
            )
        )
    return rows


def find_pair_contributions(
    named_pair: tuple[str, tuple[tuple[str, str], tuple[str, str]]],
    directions: tuple[Direction, Direction],
    analysis: tuple[str, int],
    source_components: dict[Node, str],
) -> list[ContributionsRow]:
    """Sum both directions' contributions over the nodes of their pair, by group.

    Parameters
    ----------
    named_pair
        The pair's name, and its first and second (comparison, direction).
    directions
        The first and the second direction, from the same source graph.
    analysis
        (analysis kind, number of bands): one of DIFFERENCE_ANALYSES; each
        direction makes its bands and cells among the pair's nodes
        (find_pair_nodes), as its index over them does.
    source_components
        The component name of every cycle node of the source graph
        (cell_descriptions.name_components).

    Returns
    -------
    list[ContributionsRow]
        The first direction's row, then the second's. The contributions
        of all their nodes, over the sum of their grounding shares, are the
        overlap over the pair's nodes minus its shuffle mean.
    """
    pair, comparisons = named_pair
    common_nodes = find_pair_nodes(directions, analysis)
    kind, band_count = find_measured_analysis(analysis)
    rows = []
    for side in range(2):
        comparison, direction_name = comparisons[side]
        prepared = prepare_analysis(directions[side], kind, band_count, common_nodes)
        shares = find_point_shares(prepared.source, prepared.target)
        rows.append(
            ContributionsRow(
                pair=pair,
                analysis=analysis[0],
                band_count=analysis[1],
                comparison=comparison,
                direction=direction_name,
                node_count=len(prepared.kept),
                grounding_share_total=float(shares[0].sum()),
                groups=group_contributions(
                    directions[side], kind, prepared, shares, source_components
                ),
            )
        )
    return rows
