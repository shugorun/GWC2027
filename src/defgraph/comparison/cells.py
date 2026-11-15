"""Bands, shuffle cells, and rank correlations within cells.

Nothing here reads or writes a file (docs/comparison.md §2).
The source nodes of a comparison are put into bands of each value the
analysis holds fixed, separately for each part of speech, and the nodes
that share a part of speech and every band form one shuffle cell. A band
number is the number of bands times the share of the nodes of the same
part of speech with a smaller value, rounded down, computed with whole
numbers so that no rounding error can move a node. Nodes with equal values
get the same band. Band numbers are not renumbered when a band is empty: a
cell is named by its band numbers, so an empty band changes no cell.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence


def find_bands(values: Sequence[float], band_count: int) -> list[int]:
    """Return the band number of every value among the given values.

    Parameters
    ----------
    values
        One value per node, of all the nodes the bands are cut over (for
        shuffle cells, the nodes of one part of speech).
    band_count
        The number of bands, at least 1.

    Returns
    -------
    list[int]
        For each value, band_count times the number of values below it,
        divided by the number of values and rounded down: from 0 to
        band_count - 1.

    Raises
    ------
    ValueError
        If band_count is below 1.
    """
    if band_count < 1:
        message = f"the number of bands must be at least 1, not {band_count}"
        raise ValueError(message)
    sorted_values = sorted(values)
    bands = []
    for value in values:
        smaller_count = bisect.bisect_left(sorted_values, value)
        bands.append(band_count * smaller_count // len(values))
    return bands


def find_cell_keys(
    parts_of_speech: Sequence[str],
    held_values: Sequence[Sequence[int]],
    band_count: int,
) -> list[tuple[str | int, ...]]:
    """Return the shuffle cell of every node, as its part of speech and bands.

    Parameters
    ----------
    parts_of_speech
        The part of speech of each node.
    held_values
        The values held fixed, one sequence per value, each with one item
        per node in the same order.
    band_count
        The number of bands of every value.

    Returns
    -------
    list[tuple[str | int, ...]]
        For each node, its part of speech followed by its band of each held
        value, the bands found among the nodes of its part of speech.

    Raises
    ------
    ValueError
        If a held value does not have one item per node.
    """
    node_count = len(parts_of_speech)
    for values in held_values:
        if len(values) != node_count:
            message = f"{len(values)} values for {node_count} nodes"
            raise ValueError(message)
    positions_by_pos: dict[str, list[int]] = {}
    for position, pos in enumerate(parts_of_speech):
        positions_by_pos.setdefault(pos, []).append(position)
    keys: list[list[str | int]] = []
    for pos in parts_of_speech:
        keys.append([pos])
    for values in held_values:
        for positions in positions_by_pos.values():
            pos_values = []
            for position in positions:
                pos_values.append(values[position])
            pos_bands = find_bands(pos_values, band_count)
            for position, band in zip(positions, pos_bands, strict=True):
                keys[position].append(band)
    cell_keys = []
    for key in keys:
        cell_keys.append(tuple(key))
    return cell_keys


def group_cells(cell_keys: Sequence[tuple[str | int, ...]]) -> list[list[int]]:
    """Return the positions of the nodes of each shuffle cell.

    Parameters
    ----------
    cell_keys
        The cell of each node, as find_cell_keys gives them.

    Returns
    -------
    list[list[int]]
        One list per cell, cells sorted by their key, positions in
        increasing order.
    """
    positions_by_key: dict[tuple[str | int, ...], list[int]] = {}
    for position, key in enumerate(cell_keys):
        positions_by_key.setdefault(key, []).append(position)
    cells = []
    for key in sorted(positions_by_key, key=_get_cell_sort_key):
        cells.append(positions_by_key[key])
    return cells


def _get_cell_sort_key(key: tuple[str | int, ...]) -> tuple[str, ...]:
    """Sort cells by part of speech, then by bands as zero-padded numbers."""
    parts = [str(key[0])]
    for band in key[1:]:
        parts.append(f"{band:06d}")
    return tuple(parts)


def rank_with_ties(values: Sequence[float]) -> list[float]:
    """Return the rank of every value, 1 for the smallest; ties share their mean rank.

    Parameters
    ----------
    values
        The values.

    Returns
    -------
    list[float]
        The rank of each value, in the order of values.
    """
    order = sorted(range(len(values)), key=lambda position: values[position])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        mean_rank = (start + end) / 2 + 1
        for place in range(start, end + 1):
            ranks[order[place]] = mean_rank
        start = end + 1
    return ranks


def find_within_cell_rank_correlation(
    first: Sequence[float], second: Sequence[float], cells: Sequence[Sequence[int]]
) -> float | None:
    """Return the rank correlation of two values inside cells, averaged over cells.

    Inside each cell, both values are ranked (ties share their mean rank)
    and the correlation of the ranks is taken (Spearman's). The result is
    the mean of these correlations, each cell weighted by its number of
    nodes, so that every node counts the same and a large cell does not
    outweigh the others. A difference between cells adds nothing. A cell
    in which either value is the same at every node, such as a cell of one
    node, has no correlation and is left out.

    Parameters
    ----------
    first
        One value per node, such as the grounding share.
    second
        Another value per node, such as the out-degree.
    cells
        The positions of the nodes of each cell; every node is in one cell.

    Returns
    -------
    float | None
        The correlation, from -1 to 1; None when no cell has one.
    """
    weighted_sum = 0.0
    counted_node_count = 0
    for positions in cells:
        cell_correlation = _find_cell_rank_correlation(first, second, positions)
        if cell_correlation is None:
            continue
        weighted_sum += cell_correlation * len(positions)
        counted_node_count += len(positions)
    if counted_node_count == 0:
        return None
    return weighted_sum / counted_node_count


def _find_cell_rank_correlation(
    first: Sequence[float], second: Sequence[float], positions: Sequence[int]
) -> float | None:
    """Return Spearman's correlation in one cell, None if either value is constant."""
    first_centered = _center_ranks(first, positions)
    second_centered = _center_ranks(second, positions)
    products = 0.0
    first_squares = 0.0
    second_squares = 0.0
    for first_rank, second_rank in zip(first_centered, second_centered, strict=True):
        products += first_rank * second_rank
        first_squares += first_rank * first_rank
        second_squares += second_rank * second_rank
    if first_squares == 0 or second_squares == 0:
        return None
    return products / math.sqrt(first_squares * second_squares)


def _center_ranks(values: Sequence[float], positions: Sequence[int]) -> list[float]:
    """Return each node's rank in its cell minus the cell's mean rank, in order."""
    cell_values = []
    for position in positions:
        cell_values.append(values[position])
    mean_rank = (len(positions) + 1) / 2
    centered_ranks = []
    for rank in rank_with_ties(cell_values):
        centered_ranks.append(rank - mean_rank)
    return centered_ranks
