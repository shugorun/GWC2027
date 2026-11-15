"""Where a comparison's overlap comes from, and how large its shuffle cells are.

Nothing here reads or writes a file (docs/comparison.md §8). The
contribution of a kept source node is its grounding share times its
excess translation share (docs/comparison.md §6); the contributions of a direction add
up to the sum of the grounding shares times the overlap minus its shuffle
mean. They are summed over groups of source nodes: by the strongly
connected component the node lies in (the Core, or another component by
its number of nodes), by where its translations lie in the target graph,
by both, by part of speech, and by two coarser splits: the Core against
the other components, and the nodes with a translation in the target Core
against those with none there. The cells are described by their sizes,
in nodes and in grounding shares: a node alone in its cell adds the same
amount to the overlap, its shuffle mean and its largest value, so it
drops out of the preservation index.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from defgraph.comparison.directions import (
    SMALL_CELL_SIZE,
    Direction,
    Language,
    PreparedAnalysis,
)
from defgraph.graph.types import DefinitionGraph, Node
from defgraph.kernel.components import find_components

# The groups of components other than the Core, by their number of nodes:
# (name, fewest nodes, most nodes). find_components leaves out single
# nodes, which lie on no cycle.
COMPONENT_SIZE_RANGES = (
    ("2", 2, 2),
    ("3-5", 3, 5),
    ("6-50", 6, 50),
    ("51+", 51, None),
)
CORE_GROUP = "Core"
# The nodes of every component other than the Core, together.
OUTSIDE_CORE_GROUP = "outside_core"
# Where a node's translations lie in the target graph.
ALL_IN_TARGET_CORE = "all_in_target_core"
SOME_IN_TARGET_CORE = "some_in_target_core"
NONE_IN_TARGET_CORE = "none_in_target_core"
# The nodes with at least one translation in the target Core, together.
ANY_IN_TARGET_CORE = "any_in_target_core"
# The ranges of cell sizes, in nodes: (name, fewest, most).
CELL_SIZE_RANGES = (
    ("1", 1, 1),
    ("2_3", 2, 3),
    ("4_9", 4, 9),
    ("10_49", 10, 49),
    ("50_99", 50, 99),
    ("100_up", 100, None),
)


@dataclass(frozen=True, slots=True)
class ContributionGroup:
    """The sums of one group of kept source nodes.

    grounding_share_sum, contribution_sum, translation_share_sum and
    cell_mean_sum add up each node's grounding share, contribution,
    translation share and the mean translation share of its cell;
    zero_translation_share_count counts the nodes with translation share 0.
    """

    grouping: str
    group: str
    node_count: int
    grounding_share_sum: float
    contribution_sum: float
    translation_share_sum: float
    cell_mean_sum: float
    zero_translation_share_count: int


@dataclass(frozen=True, slots=True)
class CellSizes:
    """The sizes of an analysis's cells.

    median_node_cell_size is the size of the cell that holds the median
    node; the single-node and small-cell counts are those of the nodes in
    cells of 1 and of at most SMALL_CELL_SIZE nodes, with the shares of
    nodes and of grounding shares they hold. range_node_shares and
    range_grounding_shares follow CELL_SIZE_RANGES.
    """

    node_count: int
    cell_count: int
    median_cell_size: float
    median_node_cell_size: float
    largest_cell_size: int
    single_node_cell_node_count: int
    single_node_cell_grounding_share: float
    small_cell_node_count: int
    small_cell_grounding_share: float
    range_node_shares: tuple[float, ...]
    range_grounding_shares: tuple[float, ...]


def name_size_range(size: int, ranges: Sequence[tuple[str, int, int | None]]) -> str:
    """Return the name of the range a size lies in.

    Parameters
    ----------
    size
        A number of nodes.
    ranges
        (name, fewest, most) in increasing order; most None has no end.

    Returns
    -------
    str
        The name of the range.

    Raises
    ------
    ValueError
        If no range holds the size.
    """
    for name, fewest, most in ranges:
        if size >= fewest and (most is None or size <= most):
            return name
    message = f"no range holds the size {size}"
    raise ValueError(message)


def name_components(graph: DefinitionGraph) -> dict[Node, str]:
    """Name the strongly connected component of every node by its size.

    Parameters
    ----------
    graph
        A definition graph.

    Returns
    -------
    dict[Node, str]
        CORE_GROUP for the nodes of the Core, otherwise the name of the
        COMPONENT_SIZE_RANGES range of the component's number of nodes;
        nodes on no cycle, which find_components leaves out, are left out.
    """
    names = {}
    for number, component in enumerate(find_components(graph)):
        name = CORE_GROUP
        if number > 0:
            name = name_size_range(len(component.nodes), COMPONENT_SIZE_RANGES)
        for node in component.nodes:
            names[node] = name
    return names


def place_translations(translations: Sequence[Node], target: Language) -> str:
    """Say where a node's translations lie in the target graph.

    Parameters
    ----------
    translations
        The node's translations.
    target
        The target language.

    Returns
    -------
    str
        ALL_IN_TARGET_CORE, SOME_IN_TARGET_CORE or NONE_IN_TARGET_CORE.
    """
    core_count = 0
    for translation in translations:
        core_count += translation in target.core_numbers
    if translations and core_count == len(translations):
        return ALL_IN_TARGET_CORE
    if core_count > 0:
        return SOME_IN_TARGET_CORE
    return NONE_IN_TARGET_CORE


def find_cell_means(
    values: npt.NDArray[np.float64], cells: Sequence[Sequence[int]]
) -> npt.NDArray[np.float64]:
    """Return, for every node, the mean of the values of its cell.

    Parameters
    ----------
    values
        One value per node.
    cells
        The positions of the nodes of each cell; every node is in one cell.

    Returns
    -------
    numpy.ndarray
        The mean of each node's cell, in node order.
    """
    means = np.zeros(len(values), dtype=np.float64)
    for positions in cells:
        cell_mean = float(values[list(positions)].mean())
        for position in positions:
            means[position] = cell_mean
    return means


def find_contribution(
    grounding_share: float, translation_share: float, cell_mean: float
) -> float:
    """Return a node's contribution to the rise of the overlap above chance.

    Parameters
    ----------
    grounding_share
        The node's grounding share.
    translation_share
        The node's translation share.
    cell_mean
        The mean translation share of the node's shuffle cell.

    Returns
    -------
    float
        The grounding share times the excess translation share, the
        translation share minus the cell mean. Adding 0.0 turns -0.0 into
        0.0, so that a node with grounding share 0 is not written as a
        negative contribution.
    """
    return grounding_share * (translation_share - cell_mean) + 0.0


def group_contributions(
    direction: Direction,
    analysis_kind: str,
    prepared: PreparedAnalysis,
    shares: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    source_components: dict[Node, str],
) -> list[ContributionGroup]:
    """Sum the contributions of an analysis's kept nodes by group.

    Parameters
    ----------
    direction
        The direction.
    analysis_kind
        The analysis kind; for core_only only the translations in the
        target Core count, as the analysis counts them.
    prepared
        The analysis's kept nodes and cells.
    shares
        The grounding share and the translation share of each kept node.
    source_components
        The component name of every cycle node of the source
        (name_components).

    Returns
    -------
    list[ContributionGroup]
        One group per grouping and group, sorted by grouping and group:
        all (every kept node), part_of_speech, source_component,
        source_component_and_translations, source_core_or_outside (Core
        or outside_core), target_core_or_outside (any_in_target_core or
        none_in_target_core) and translations. Each grouping holds every
        kept node once.
    """
    grounding_shares, translation_shares = shares
    cell_means = find_cell_means(translation_shares, prepared.cells)
    sums: dict[tuple[str, str], list[float]] = {}
    for place, position in enumerate(prepared.kept):
        node = direction.source.cycle_nodes[position]
        translations = direction.translations[position]
        if analysis_kind == "core_only":
            translations = _keep_core_translations(translations, direction.target)
        where = place_translations(translations, direction.target)
        component = source_components[node]
        values = (
            float(grounding_shares[place]),
            find_contribution(
                float(grounding_shares[place]),
                float(translation_shares[place]),
                float(cell_means[place]),
            ),
            float(translation_shares[place]),
            float(cell_means[place]),
        )
        for key in (
            ("all", "all"),
            ("part_of_speech", node.pos),
            ("source_component", component),
            ("source_component_and_translations", f"{component} | {where}"),
            ("source_core_or_outside", _name_core_or_outside(component)),
            ("target_core_or_outside", _name_any_or_none(where)),
            ("translations", where),
        ):
            _add_to_group(sums, key, values)
    groups = []
    for (grouping, group), totals in sorted(sums.items()):
        groups.append(
            ContributionGroup(
                grouping=grouping,
                group=group,
                node_count=int(totals[0]),
                grounding_share_sum=totals[1],
                contribution_sum=totals[2],
                translation_share_sum=totals[3],
                cell_mean_sum=totals[4],
                zero_translation_share_count=int(totals[5]),
            )
        )
    return groups


def _name_core_or_outside(component: str) -> str:
    """Return CORE_GROUP for a node of the Core, else OUTSIDE_CORE_GROUP."""
    if component == CORE_GROUP:
        return CORE_GROUP
    return OUTSIDE_CORE_GROUP


def _name_any_or_none(where: str) -> str:
    """Return NONE_IN_TARGET_CORE as it is, else ANY_IN_TARGET_CORE."""
    if where == NONE_IN_TARGET_CORE:
        return NONE_IN_TARGET_CORE
    return ANY_IN_TARGET_CORE


def _keep_core_translations(
    translations: Sequence[Node], target: Language
) -> tuple[Node, ...]:
    """Return the translations that lie in the target Core."""
    core_translations = []
    for translation in translations:
        if translation in target.core_numbers:
            core_translations.append(translation)
    return tuple(core_translations)


def _add_to_group(
    sums: dict[tuple[str, str], list[float]],
    key: tuple[str, str],
    values: tuple[float, float, float, float],
) -> None:
    """Add one node's grounding share, contribution, shares and count to a group."""
    totals = sums.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    totals[0] += 1
    for column, value in enumerate(values):
        totals[column + 1] += value
    totals[5] += values[2] == 0


def describe_cell_sizes(
    cells: Sequence[Sequence[int]], grounding_shares: npt.NDArray[np.float64]
) -> CellSizes:
    """Describe the sizes of an analysis's cells, in nodes and grounding shares.

    Parameters
    ----------
    cells
        The positions of the nodes of each cell.
    grounding_shares
        The grounding share of each node.

    Returns
    -------
    CellSizes
        Counts, medians and the shares held by cells of each size.
    """
    sizes = []
    node_sizes = []
    range_nodes = dict.fromkeys(_list_range_names(), 0)
    range_shares = dict.fromkeys(_list_range_names(), 0.0)
    for positions in cells:
        size = len(positions)
        sizes.append(size)
        node_sizes += [size] * size
        name = name_size_range(size, CELL_SIZE_RANGES)
        range_nodes[name] += size
        range_shares[name] += float(grounding_shares[list(positions)].sum())
    node_count = len(node_sizes)
    total_share = float(grounding_shares.sum())
    small_names = []
    for name, _, most in CELL_SIZE_RANGES:
        if most is not None and most <= SMALL_CELL_SIZE:
            small_names.append(name)
    node_shares = []
    grounding_range_shares = []
    for name in _list_range_names():
        node_shares.append(range_nodes[name] / node_count)
        grounding_range_shares.append(range_shares[name] / total_share)
    return CellSizes(
        node_count=node_count,
        cell_count=len(cells),
        median_cell_size=float(statistics.median(sizes)),
        median_node_cell_size=float(statistics.median(node_sizes)),
        largest_cell_size=max(sizes),
        single_node_cell_node_count=range_nodes["1"],
        single_node_cell_grounding_share=range_shares["1"] / total_share,
        small_cell_node_count=int(_add_ranges(range_nodes, small_names)),
        small_cell_grounding_share=_add_ranges(range_shares, small_names) / total_share,
        range_node_shares=tuple(node_shares),
        range_grounding_shares=tuple(grounding_range_shares),
    )


def _list_range_names() -> list[str]:
    """Return the names of CELL_SIZE_RANGES, in order."""
    names = []
    for name, _, _ in CELL_SIZE_RANGES:
        names.append(name)
    return names


def _add_ranges(values: dict[str, int] | dict[str, float], names: list[str]) -> float:
    """Return the sum of the values of the named ranges."""
    total = 0.0
    for name in names:
        total += values[name]
    return total
