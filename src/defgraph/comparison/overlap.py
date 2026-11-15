"""Overlap, its mean and largest value over shuffles, and the measures built on them.

Nothing here reads or writes a file (docs/comparison.md §2). The
overlap from a source language to a target language is the sum over source
nodes of grounding share times translation share, divided by the sum of
the grounding shares. A shuffle moves the grounding shares among the nodes
of each shuffle cell and leaves every translation share in place, so the
denominator never changes. Its mean over all shuffles is exact: in a cell
of n nodes, each node gets each of the cell's grounding shares with
probability 1/n. Its largest value pairs the grounding shares and the
translation shares of each cell in the same order (the rearrangement
inequality). The p-value and the chance 99th percentile come from drawn
shuffles.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

# A shuffle whose overlap is below the observed one by no more than this is
# counted as reaching it. Overlaps lie between 0 and 1, and a shuffle that
# only moves equal shares can differ from the observed overlap by rounding
# alone; counting such ties can only raise the p-value.
TIE_TOLERANCE = 1e-12


def find_overlap(
    grounding_shares: npt.NDArray[np.float64],
    translation_shares: npt.NDArray[np.float64],
) -> float:
    """Return the overlap.

    Parameters
    ----------
    grounding_shares
        The grounding share of each source node.
    translation_shares
        The translation share of each source node, in the same order.

    Returns
    -------
    float
        The sum of grounding share times translation share, divided by the
        sum of the grounding shares.

    Raises
    ------
    ValueError
        If the grounding shares add up to 0.
    """
    total = float(grounding_shares.sum())
    if total <= 0:
        message = "the grounding shares of the source nodes add up to 0"
        raise ValueError(message)
    return float(grounding_shares @ translation_shares) / total


def find_shuffle_mean(
    grounding_shares: npt.NDArray[np.float64],
    translation_shares: npt.NDArray[np.float64],
    cells: Sequence[Sequence[int]],
) -> float:
    """Return the mean overlap over all shuffles, computed exactly.

    Parameters
    ----------
    grounding_shares
        The grounding share of each source node.
    translation_shares
        The translation share of each source node.
    cells
        The positions of the nodes of each shuffle cell.

    Returns
    -------
    float
        The sum over cells of (sum of grounding shares) times (sum of
        translation shares) divided by the cell's number of nodes, divided
        by the sum of all grounding shares.
    """
    total = 0.0
    for positions in cells:
        cell_grounding = float(grounding_shares[positions].sum())
        cell_translation = float(translation_shares[positions].sum())
        total += cell_grounding * cell_translation / len(positions)
    return total / float(grounding_shares.sum())


def find_largest_overlap(
    grounding_shares: npt.NDArray[np.float64],
    translation_shares: npt.NDArray[np.float64],
    cells: Sequence[Sequence[int]],
) -> float:
    """Return the largest overlap that any shuffle can give.

    Parameters
    ----------
    grounding_shares
        The grounding share of each source node.
    translation_shares
        The translation share of each source node.
    cells
        The positions of the nodes of each shuffle cell.

    Returns
    -------
    float
        The overlap when, in every cell, the largest grounding share goes
        with the largest translation share, the second largest with the
        second largest, and so on.
    """
    total = 0.0
    for positions in cells:
        sorted_grounding = np.sort(grounding_shares[positions])
        sorted_translation = np.sort(translation_shares[positions])
        total += float(sorted_grounding @ sorted_translation)
    return total / float(grounding_shares.sum())


def find_preservation_index(
    overlap: float, shuffle_mean: float, largest_overlap: float
) -> float:
    """Return how far the overlap rises above chance, as a share of the largest rise.

    Parameters
    ----------
    overlap
        The observed overlap, or that of one shuffle.
    shuffle_mean
        The mean overlap over all shuffles.
    largest_overlap
        The largest overlap any shuffle can give.

    Returns
    -------
    float
        (overlap - shuffle_mean) / (largest_overlap - shuffle_mean): 0 at
        chance, 1 at the largest overlap.

    Raises
    ------
    ValueError
        If no shuffle can rise above the mean (every cell holds equal
        grounding shares or equal translation shares), so that the index is
        not defined.
    """
    largest_rise = largest_overlap - shuffle_mean
    if largest_rise <= TIE_TOLERANCE:
        message = "no shuffle can rise above the mean: no preservation index"
        raise ValueError(message)
    return (overlap - shuffle_mean) / largest_rise


def find_overlap_ratio(overlap: float, shuffle_mean: float) -> float:
    """Return the overlap divided by its mean over all shuffles.

    Parameters
    ----------
    overlap
        The observed overlap.
    shuffle_mean
        The mean overlap over all shuffles.

    Returns
    -------
    float
        overlap / shuffle_mean.

    Raises
    ------
    ValueError
        If the mean is 0.
    """
    if shuffle_mean <= 0:
        message = "the mean overlap over shuffles is 0: no overlap ratio"
        raise ValueError(message)
    return overlap / shuffle_mean


def check_cells(cells: Sequence[Sequence[int]], node_count: int) -> None:
    """Raise unless the cells hold every node exactly once.

    Parameters
    ----------
    cells
        The positions of the nodes of each shuffle cell.
    node_count
        The number of source nodes.

    Raises
    ------
    ValueError
        If a cell is empty, or a position is missing, repeated or out of
        range.
    """
    seen = [False] * node_count
    for positions in cells:
        if not positions:
            message = "an empty shuffle cell"
            raise ValueError(message)
        for position in positions:
            if not 0 <= position < node_count or seen[position]:
                message = f"position {position} is out of range or in two cells"
                raise ValueError(message)
            seen[position] = True
    if not all(seen):
        message = "a source node is in no shuffle cell"
        raise ValueError(message)


def draw_shuffle_order(
    cells: Sequence[Sequence[int]], node_count: int, generator: random.Random
) -> npt.NDArray[np.int64]:
    """Draw one shuffle: which node's grounding share each node gets.

    Parameters
    ----------
    cells
        The positions of the nodes of each shuffle cell; every node is in
        exactly one cell (check_cells).
    node_count
        The number of source nodes.
    generator
        The random generator of the shuffles.

    Returns
    -------
    numpy.ndarray
        For each node, the position of the node whose grounding share it
        gets: a uniformly random order within each cell.
    """
    order = np.zeros(node_count, dtype=np.int64)
    for positions in cells:
        shuffled = list(positions)
        generator.shuffle(shuffled)
        order[list(positions)] = shuffled
    return order


def draw_shuffle_overlaps(
    grounding_shares: npt.NDArray[np.float64],
    translation_shares: npt.NDArray[np.float64],
    cells: Sequence[Sequence[int]],
    shuffle_count: int,
    generator: random.Random,
) -> npt.NDArray[np.float64]:
    """Return the overlaps of shuffle_count drawn shuffles, in drawing order.

    Parameters
    ----------
    grounding_shares
        The grounding share of each source node.
    translation_shares
        The translation share of each source node.
    cells
        The positions of the nodes of each shuffle cell.
    shuffle_count
        The number of shuffles.
    generator
        The random generator of the shuffles.

    Returns
    -------
    numpy.ndarray
        One overlap per shuffle.
    """
    check_cells(cells, len(grounding_shares))
    total = float(grounding_shares.sum())
    overlaps = np.zeros(shuffle_count, dtype=np.float64)
    for index in range(shuffle_count):
        order = draw_shuffle_order(cells, len(grounding_shares), generator)
        overlaps[index] = float(grounding_shares[order] @ translation_shares) / total
    return overlaps


def find_p_value(overlap: float, shuffle_overlaps: npt.NDArray[np.float64]) -> float:
    """Return the p-value of the observed overlap against drawn shuffles.

    Parameters
    ----------
    overlap
        The observed overlap.
    shuffle_overlaps
        The overlaps of the drawn shuffles.

    Returns
    -------
    float
        One plus the number of shuffles whose overlap is at least the
        observed one (within TIE_TOLERANCE), divided by one plus the number
        of shuffles.
    """
    reaching = shuffle_overlaps >= overlap - TIE_TOLERANCE
    return (1 + int(np.count_nonzero(reaching))) / (1 + len(shuffle_overlaps))


def find_chance_percentile(
    shuffle_overlaps: npt.NDArray[np.float64],
    shuffle_mean: float,
    largest_overlap: float,
) -> float:
    """Return the 99th percentile of the preservation index over drawn shuffles.

    Parameters
    ----------
    shuffle_overlaps
        The overlaps of the drawn shuffles.
    shuffle_mean
        The mean overlap over all shuffles.
    largest_overlap
        The largest overlap any shuffle can give.

    Returns
    -------
    float
        The 99th percentile of the shuffles' preservation indexes, with
        numpy's default linear interpolation between neighboring values.
    """
    indexes = []
    for shuffle_overlap in shuffle_overlaps.tolist():
        indexes.append(
            find_preservation_index(shuffle_overlap, shuffle_mean, largest_overlap)
        )
    return float(np.quantile(np.array(indexes, dtype=np.float64), 0.99))
