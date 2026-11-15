"""The source swap: one target graph, the grounding shares of PWN or of Wiktionary.

Nothing here reads or writes a file (docs/comparison.md §9).
A Wiktionary node takes the synsets of the same headword in pwn/shared/L1,
so into jwn/all/L1 it has the translations that the same headword has in
the main comparison, and into pwn/shared/L1 those of PWN's self
comparison. Over the common source nodes, with the same shuffle cells,
the two preservation indexes then differ only in the grounding shares.
Their difference says how much more PWN's grounding shares agree with the
target than those of a dictionary written independently of PWN, and the
reproduced share how much of PWN's agreement that dictionary also reaches.
Both indexes are also divided by the index of the target graph's self
comparison, with the same analysis and bands, as differences.py divides
them, so that they read as normalized preservation indexes. Dividing both
by the same number leaves the reproduced share as it is.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from defgraph.comparison.analysis import find_point_shares, measure_overlap
from defgraph.comparison.differences import (
    NO_DIVISORS,
    NodeShares,
    find_cell_index,
    find_interval,
    normalize_index,
    number_cells,
    resample_index_pairs,
    subtract_indexes,
)
from defgraph.comparison.directions import (
    PWN_HEADWORD_TRANSLATION,
    SYNSET_TRANSLATION,
    Direction,
    Language,
    RunCounts,
    make_direction,
    prepare_analysis,
    select_positions,
)
from defgraph.comparison.self_comparison import make_self_direction
from defgraph.graph.types import Node, get_node_sort_key

# The target graphs, named by their dictionary: jwn/all/L1, and
# pwn/shared/L1 itself.
SWAP_TARGETS = ("jwn", "pwn")
# The whole graph, and the Core alone, each in five bands as the main
# analysis of the comparisons.
SWAP_ANALYSES = (("main_cells", 5), ("core_only", 5))
# The main cells hold the sense count in both source graphs, since each
# source's grounding shares follow its own senses. The other two rules
# hold one of them only, to show how much the choice moves the result.
BOTH_SENSE_COUNTS = "both_sense_counts"
PWN_SENSE_COUNT = "pwn_sense_count"
WKT_SENSE_COUNT = "wkt_sense_count"
SWAP_CELL_RULES = (BOTH_SENSE_COUNTS, PWN_SENSE_COUNT, WKT_SENSE_COUNT)
# Both sides multiply the same batch shares of the same translations, so
# their translation shares agree to the last digits; a larger gap means
# that the translations differ and the swap does not hold.
TRANSLATION_SHARE_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class SwapShares:
    """The common source nodes of a source swap and what each side gives them.

    The arrays and key lists follow the order of nodes. A cell key is
    (part of speech, sense band, translation band), with the sense band
    of the side's own source graph.
    """

    nodes: tuple[Node, ...]
    pwn_grounding_shares: npt.NDArray[np.float64]
    wkt_grounding_shares: npt.NDArray[np.float64]
    translation_shares: npt.NDArray[np.float64]
    pwn_cell_keys: tuple[tuple[str | int, ...], ...]
    wkt_cell_keys: tuple[tuple[str | int, ...], ...]


@dataclass(frozen=True, slots=True)
class SwapGenerators:
    """The random generators of one source swap, one per role."""

    resampling: random.Random
    pwn_shuffles: random.Random
    wkt_shuffles: random.Random


@dataclass(frozen=True, slots=True)
class SwapMeasures:
    """Every number of one source swap and cell rule.

    Pairs hold the value with PWN's grounding shares, then the one with
    Wiktionary's. self_index is the index of the target graph's self
    comparison that divides both indexes; the normalized difference is
    PWN's normalized index minus Wiktionary's. An index, a share or an
    interval is None when it is not defined; an interval is (2.5th
    percentile, 97.5th percentile).
    """

    common_source_node_count: int
    cell_count: int
    preservation_indexes: tuple[float | None, float | None]
    p_values: tuple[float, float]
    difference: float | None
    difference_interval: tuple[float, float] | None
    reproduced_share: float | None
    reproduced_share_interval: tuple[float, float] | None
    self_index: float | None
    normalized_indexes: tuple[float | None, float | None]
    normalized_difference: float | None
    normalized_difference_interval: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class SwapRow:
    """One row of the output: a target, an analysis and a cell rule."""

    target: str
    analysis: str
    band_count: int
    cell_rule: str
    measures: SwapMeasures


def make_swap_directions(
    pwn: Language, jwn: Language, wiktionary: Language
) -> dict[str, tuple[Direction, Direction]]:
    """Return the two directions into each target graph.

    Parameters
    ----------
    pwn
        pwn/shared/L1.
    jwn
        jwn/all/L1.
    wiktionary
        wkt/pwn_shared/L1.

    Returns
    -------
    dict[str, tuple[Direction, Direction]]
        For each of SWAP_TARGETS, the direction from PWN and the one from
        Wiktionary: into JWN through synsets, as the main comparison and
        wiktionary_jwn translate; into PWN through synsets, as PWN's self
        comparison and wiktionary_shared_synsets translate.
    """
    pwn_senses = pwn.senses
    return {
        "jwn": (
            make_direction("pwn_to_jwn", pwn, jwn, SYNSET_TRANSLATION),
            make_direction(
                "wkt_to_jwn", wiktionary, jwn, PWN_HEADWORD_TRANSLATION, pwn_senses
            ),
        ),
        "pwn": (
            make_self_direction(pwn, SYNSET_TRANSLATION, ()),
            make_direction(
                "wkt_to_pwn", wiktionary, pwn, PWN_HEADWORD_TRANSLATION, pwn_senses
            ),
        ),
    }


def find_swap_nodes(
    directions: tuple[Direction, Direction], kind: str
) -> tuple[Node, ...]:
    """Return the common source nodes of a source swap.

    Parameters
    ----------
    directions
        The direction from PWN and the one from Wiktionary, into the same
        target graph.
    kind
        main_cells or core_only (directions.ANALYSIS_KINDS).

    Returns
    -------
    tuple[Node, ...]
        The headwords that both directions keep for the analysis (cycle
        nodes with a translation; for core_only, Core nodes with one in the
        target Core), in the order of nodes.tsv.

    Raises
    ------
    ValueError
        If the directions have different targets or no node in common.
    """
    pwn_direction, wkt_direction = directions
    if pwn_direction.target.graph.graph_id != wkt_direction.target.graph.graph_id:
        message = (
            f"{pwn_direction.name} and {wkt_direction.name} have different targets"
        )
        raise ValueError(message)
    kept_nodes = []
    for direction in directions:
        _, kept = select_positions(direction, kind)
        nodes = set()
        for position in kept:
            nodes.add(direction.source.cycle_nodes[position])
        kept_nodes.append(nodes)
    common_nodes = kept_nodes[0] & kept_nodes[1]
    if not common_nodes:
        message = f"{pwn_direction.name} and {wkt_direction.name} share no source node"
        raise ValueError(message)
    return tuple(sorted(common_nodes, key=get_node_sort_key))


def find_node_values(
    direction: Direction, analysis: tuple[str, int], nodes: tuple[Node, ...]
) -> dict[Node, tuple[float, float, tuple[str | int, ...]]]:
    """Return the grounding share, translation share and cell key of each node.

    Parameters
    ----------
    direction
        One direction of the swap.
    analysis
        (analysis kind, number of bands); bands are made among the nodes.
    nodes
        The common source nodes.

    Returns
    -------
    dict[Node, tuple[float, float, tuple[str | int, ...]]]
        For each node, its grounding share in the direction's source, its
        translation share in the target, and its cell key there.
    """
    kind, band_count = analysis
    prepared = prepare_analysis(direction, kind, band_count, frozenset(nodes))
    grounding_shares, translation_shares = find_point_shares(
        prepared.source, prepared.target
    )
    cell_numbers = number_cells(prepared)
    values = {}
    for row, position in enumerate(prepared.kept):
        node = direction.source.cycle_nodes[position]
        cell_key = prepared.cell_keys[int(cell_numbers[row])]
        values[node] = (
            float(grounding_shares[row]),
            float(translation_shares[row]),
            cell_key,
        )
    return values


def make_swap_shares(
    directions: tuple[Direction, Direction],
    analysis: tuple[str, int],
    nodes: tuple[Node, ...],
) -> SwapShares:
    """Line up both sides of a source swap over the common source nodes.

    The run stops (check_same_translation, check_same_cell_parts) when a
    node's two translation shares, part of speech or translation band
    differ: then the two sides are not translated alike.

    Parameters
    ----------
    directions
        The direction from PWN and the one from Wiktionary.
    analysis
        (analysis kind, number of bands).
    nodes
        The common source nodes (find_swap_nodes).

    Returns
    -------
    SwapShares
        Both sides' grounding shares and cell keys, and the translation
        shares they share.
    """
    pwn_values = find_node_values(directions[0], analysis, nodes)
    wkt_values = find_node_values(directions[1], analysis, nodes)
    pwn_grounding_shares = []
    wkt_grounding_shares = []
    translation_shares = []
    pwn_cell_keys = []
    wkt_cell_keys = []
    for node in nodes:
        pwn_share, pwn_translation_share, pwn_key = pwn_values[node]
        wkt_share, wkt_translation_share, wkt_key = wkt_values[node]
        check_same_translation(node, pwn_translation_share, wkt_translation_share)
        check_same_cell_parts(node, pwn_key, wkt_key)
        pwn_grounding_shares.append(pwn_share)
        wkt_grounding_shares.append(wkt_share)
        translation_shares.append(pwn_translation_share)
        pwn_cell_keys.append(pwn_key)
        wkt_cell_keys.append(wkt_key)
    return SwapShares(
        nodes=nodes,
        pwn_grounding_shares=np.array(pwn_grounding_shares, dtype=np.float64),
        wkt_grounding_shares=np.array(wkt_grounding_shares, dtype=np.float64),
        translation_shares=np.array(translation_shares, dtype=np.float64),
        pwn_cell_keys=tuple(pwn_cell_keys),
        wkt_cell_keys=tuple(wkt_cell_keys),
    )


def check_same_translation(node: Node, pwn_share: float, wkt_share: float) -> None:
    """Raise if a node's two translation shares differ.

    Parameters
    ----------
    node
        The node.
    pwn_share
        Its translation share in the direction from PWN.
    wkt_share
        Its translation share in the direction from Wiktionary.

    Raises
    ------
    ValueError
        If they differ by more than TRANSLATION_SHARE_TOLERANCE.
    """
    gap = abs(pwn_share - wkt_share)
    if gap > TRANSLATION_SHARE_TOLERANCE:
        message = f"the translation shares of {node} differ by {gap}"
        raise ValueError(message)


def check_same_cell_parts(
    node: Node, pwn_key: tuple[str | int, ...], wkt_key: tuple[str | int, ...]
) -> None:
    """Raise if a node's two cell keys differ in part of speech or translation band.

    Parameters
    ----------
    node
        The node.
    pwn_key
        Its cell key in the direction from PWN.
    wkt_key
        Its cell key in the direction from Wiktionary.

    Raises
    ------
    ValueError
        If the part of speech or the translation band differ, which the
        same translations among the same nodes never give.
    """
    if pwn_key[0] != wkt_key[0] or pwn_key[2] != wkt_key[2]:
        message = f"the cells of {node} differ: {pwn_key} and {wkt_key}"
        raise ValueError(message)


def number_swap_cells(shares: SwapShares, cell_rule: str) -> npt.NDArray[np.int64]:
    """Return each node's shuffle cell under a cell rule, numbered from 0.

    Parameters
    ----------
    shares
        Both sides of the swap.
    cell_rule
        One of SWAP_CELL_RULES.

    Returns
    -------
    numpy.ndarray
        For each node, the number of its cell; cells are numbered in the
        order of their keys, written as text.

    Raises
    ------
    ValueError
        If the cell rule is unknown.
    """
    if cell_rule not in SWAP_CELL_RULES:
        message = f"unknown cell rule: {cell_rule!r}"
        raise ValueError(message)
    keys: list[tuple[str | int, ...]] = []
    for pwn_key, wkt_key in zip(
        shares.pwn_cell_keys, shares.wkt_cell_keys, strict=True
    ):
        if cell_rule == BOTH_SENSE_COUNTS:
            keys.append((pwn_key[0], pwn_key[1], wkt_key[1], pwn_key[2]))
        elif cell_rule == PWN_SENSE_COUNT:
            keys.append(pwn_key)
        else:
            keys.append(wkt_key)
    numbers_by_key: dict[tuple[str | int, ...], int] = {}
    for key in sorted(set(keys), key=str):
        numbers_by_key[key] = len(numbers_by_key)
    cell_numbers = []
    for key in keys:
        cell_numbers.append(numbers_by_key[key])
    return np.array(cell_numbers, dtype=np.int64)


def find_reproduced_share(
    pwn_index: float | None, wkt_index: float | None
) -> float | None:
    """Return the reproduced share: Wiktionary's index over PWN's.

    Parameters
    ----------
    pwn_index
        The preservation index with PWN's grounding shares.
    wkt_index
        The preservation index with Wiktionary's grounding shares.

    Returns
    -------
    float | None
        wkt_index / pwn_index, or None when an index is not defined or
        PWN's is not above 0: a share of an agreement no better than chance
        says nothing.
    """
    if pwn_index is None or wkt_index is None or pwn_index <= 0:
        return None
    return wkt_index / pwn_index


def list_cells(cell_numbers: npt.NDArray[np.int64]) -> list[list[int]]:
    """Return the positions of the nodes of each cell, cells in number order.

    Parameters
    ----------
    cell_numbers
        The number of each node's cell, from 0, every number used.

    Returns
    -------
    list[list[int]]
        For each cell, the positions of its nodes in increasing order.
    """
    cell_count = int(cell_numbers.max()) + 1
    cells: list[list[int]] = [[] for _ in range(cell_count)]
    for position, cell_number in enumerate(cell_numbers.tolist()):
        cells[cell_number].append(position)
    return cells


def find_difference_interval(
    index_pairs: list[tuple[float | None, float | None]],
    divisors: tuple[float | None, float | None],
) -> tuple[float, float] | None:
    """Return the interval of the resampled differences, each index over its divisor.

    Parameters
    ----------
    index_pairs
        PWN's and Wiktionary's index in each resample, None where not
        defined.
    divisors
        The divisor of each index: the target's self comparison twice, or
        NO_DIVISORS for the difference before division.

    Returns
    -------
    tuple[float, float] | None
        The interval of differences.find_interval.
    """
    differences = []
    for index_pair in index_pairs:
        differences.append(subtract_indexes(index_pair, divisors))
    return find_interval(differences)


def find_reproduced_share_interval(
    index_pairs: list[tuple[float | None, float | None]],
) -> tuple[float, float] | None:
    """Return the interval of the resampled reproduced shares.

    Parameters
    ----------
    index_pairs
        PWN's and Wiktionary's index in each resample, None where not
        defined.

    Returns
    -------
    tuple[float, float] | None
        The interval of differences.find_interval.
    """
    reproduced_shares = []
    for index_pair in index_pairs:
        reproduced_shares.append(find_reproduced_share(*index_pair))
    return find_interval(reproduced_shares)


def measure_source_swap(
    shares: SwapShares,
    cell_rule: str,
    counts: RunCounts,
    generators: SwapGenerators,
    self_index: float | None,
) -> SwapMeasures:
    """Measure one source swap under one cell rule.

    Parameters
    ----------
    shares
        Both sides over the common source nodes (make_swap_shares).
    cell_rule
        One of SWAP_CELL_RULES.
    counts
        The number of shuffles of each p-value and of resamples of the
        intervals, at least 2.
    generators
        The random generators of the resampling and of each side's shuffles.
    self_index
        The index of the target graph's self comparison with the same
        analysis and bands, which divides both indexes; None when it is
        not defined. differences.normalize_index stops the run if it is not
        above 0.

    Returns
    -------
    SwapMeasures
        Both preservation indexes and p-values, the difference (PWN's index
        minus Wiktionary's) and the reproduced share, both indexes and their
        difference divided by self_index, each difference and share with its
        interval over the same resamples of the common source nodes.
    """
    cell_numbers = number_swap_cells(shares, cell_rule)
    pwn_side = NodeShares(
        shares.nodes,
        shares.pwn_grounding_shares,
        shares.translation_shares,
        cell_numbers,
    )
    wkt_side = NodeShares(
        shares.nodes,
        shares.wkt_grounding_shares,
        shares.translation_shares,
        cell_numbers,
    )
    indexes = (
        find_cell_index(
            pwn_side.grounding_shares, shares.translation_shares, cell_numbers
        ),
        find_cell_index(
            wkt_side.grounding_shares, shares.translation_shares, cell_numbers
        ),
    )
    index_pairs = resample_index_pairs(
        pwn_side, wkt_side, counts.resample_count, generators.resampling
    )
    divisors = (self_index, self_index)
    normalized_indexes = (
        normalize_index(indexes[0], self_index),
        normalize_index(indexes[1], self_index),
    )
    cells = list_cells(cell_numbers)
    p_values = (
        find_swap_p_value(
            pwn_side, cells, counts.shuffle_count, generators.pwn_shuffles
        ),
        find_swap_p_value(
            wkt_side, cells, counts.shuffle_count, generators.wkt_shuffles
        ),
    )
    return SwapMeasures(
        common_source_node_count=len(shares.nodes),
        cell_count=len(cells),
        preservation_indexes=indexes,
        p_values=p_values,
        difference=subtract_indexes(indexes, NO_DIVISORS),
        difference_interval=find_difference_interval(index_pairs, NO_DIVISORS),
        reproduced_share=find_reproduced_share(*indexes),
        reproduced_share_interval=find_reproduced_share_interval(index_pairs),
        self_index=self_index,
        normalized_indexes=normalized_indexes,
        normalized_difference=subtract_indexes(indexes, divisors),
        normalized_difference_interval=find_difference_interval(index_pairs, divisors),
    )


def find_swap_p_value(
    side: NodeShares,
    cells: list[list[int]],
    shuffle_count: int,
    generator: random.Random,
) -> float:
    """Return the p-value of one side's overlap against shuffles within the cells.

    Parameters
    ----------
    side
        One side's grounding shares and the translation shares.
    cells
        The positions of the nodes of each shuffle cell.
    shuffle_count
        The number of shuffles.
    generator
        The random generator of the shuffles.

    Returns
    -------
    float
        The p-value of analysis.measure_overlap.
    """
    measures = measure_overlap(
        side.grounding_shares, side.translation_shares, cells, shuffle_count, generator
    )
    return measures.p_value
