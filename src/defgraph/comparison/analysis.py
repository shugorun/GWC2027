"""One analysis: the overlap of one direction, its shuffles and its Monte Carlo error.

Nothing here reads or writes a file (docs/comparison.md §2). The
grounding shares of the source nodes come from the source Core's batches
or, outside the Core, from exact values; the translation shares come from
the target Core's batches and exact values. Point estimates use every
batch; the Monte Carlo error recomputes every measure from resampled
batches. When every cell holds equal grounding shares or equal translation
shares, no shuffle can rise above the mean, and the preservation index and
its chance 99th percentile are not defined: they are then given as None,
never as a number.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from defgraph.comparison.overlap import (
    TIE_TOLERANCE,
    draw_shuffle_overlaps,
    find_chance_percentile,
    find_largest_overlap,
    find_overlap,
    find_overlap_ratio,
    find_p_value,
    find_preservation_index,
    find_shuffle_mean,
)
from defgraph.comparison.resampling import find_unit_mean, resample_unit_mean
from defgraph.comparison.translation_shares import find_translation_shares

# A standard deviation needs at least two values.
MIN_RESAMPLE_COUNT = 2


@dataclass(frozen=True, slots=True)
class SourceShares:
    """Where the grounding share of each source node comes from.

    core_columns[i] is source node i's number in the source Core, or -1
    when it lies in another component; exact_shares[i] is then its exact
    share (and 0 for a node of the Core). core_units holds, per resampling
    unit, one row per batch and one column per node of the source Core.
    """

    core_columns: npt.NDArray[np.int64]
    exact_shares: npt.NDArray[np.float64]
    core_units: list[npt.NDArray[np.float64]]


@dataclass(frozen=True, slots=True)
class TargetNone:
    """Where the translation share of each source node comes from.

    core_units holds, per resampling unit of the target, one row per batch
    and one column per source node: the share of the batch's sets of the
    target Core that hold none of the node's translations. exact_none[i] is
    the probability that no other component of the target holds one.
    """

    core_units: list[npt.NDArray[np.float64]]
    exact_none: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class OverlapMeasures:
    """The measures of one analysis from its point estimates.

    preservation_index and chance_percentile are None when they are not
    defined (no shuffle can rise above the mean).
    """

    overlap: float
    shuffle_mean: float
    largest_overlap: float
    preservation_index: float | None
    overlap_ratio: float
    p_value: float
    chance_percentile: float | None


@dataclass(frozen=True, slots=True)
class MonteCarloErrors:
    """The Monte Carlo errors of the preservation index and the overlap ratio.

    preservation_index is None when the index is not defined in every
    resample.
    """

    preservation_index: float | None
    overlap_ratio: float


def find_grounding_shares(
    source: SourceShares, core_means: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the grounding share of each source node.

    Parameters
    ----------
    source
        Where each source node's share comes from.
    core_means
        The share of every node of the source Core (all batches, or the
        resampled ones).

    Returns
    -------
    numpy.ndarray
        The Core share for nodes of the Core, the exact share for the
        others.
    """
    shares = source.exact_shares.copy()
    in_core = source.core_columns >= 0
    shares[in_core] = core_means[source.core_columns[in_core]]
    return shares


def find_point_shares(
    source: SourceShares, target: TargetNone
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the grounding shares and translation shares from all batches.

    Parameters
    ----------
    source
        Where each source node's grounding share comes from.
    target
        Where each source node's translation share comes from.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The grounding share and the translation share of each source node.
    """
    grounding_shares = find_grounding_shares(source, find_unit_mean(source.core_units))
    core_none = find_unit_mean(target.core_units)
    return grounding_shares, find_translation_shares(core_none, target.exact_none)


def is_index_defined(shuffle_mean: float, largest_overlap: float) -> bool:
    """Tell whether some shuffle can rise above the mean.

    Parameters
    ----------
    shuffle_mean
        The mean overlap over all shuffles.
    largest_overlap
        The largest overlap any shuffle can give.

    Returns
    -------
    bool
        True when the largest overlap is above the mean by more than
        rounding, so that the preservation index is defined.
    """
    return largest_overlap - shuffle_mean > TIE_TOLERANCE


def measure_overlap(
    grounding_shares: npt.NDArray[np.float64],
    translation_shares: npt.NDArray[np.float64],
    cells: Sequence[Sequence[int]],
    shuffle_count: int,
    generator: random.Random,
) -> OverlapMeasures:
    """Compute every measure of one analysis from its point estimates.

    Parameters
    ----------
    grounding_shares
        The grounding share of each source node.
    translation_shares
        The translation share of each source node.
    cells
        The positions of the nodes of each shuffle cell.
    shuffle_count
        The number of shuffles drawn for the p-value and the percentile.
    generator
        The random generator of the shuffles.

    Returns
    -------
    OverlapMeasures
        The overlap, the exact mean and largest overlap over shuffles, the
        preservation index, the overlap ratio, the p-value and the chance
        99th percentile.
    """
    overlap = find_overlap(grounding_shares, translation_shares)
    shuffle_mean = find_shuffle_mean(grounding_shares, translation_shares, cells)
    largest = find_largest_overlap(grounding_shares, translation_shares, cells)
    shuffle_overlaps = draw_shuffle_overlaps(
        grounding_shares, translation_shares, cells, shuffle_count, generator
    )
    index = None
    percentile = None
    if is_index_defined(shuffle_mean, largest):
        index = find_preservation_index(overlap, shuffle_mean, largest)
        percentile = find_chance_percentile(shuffle_overlaps, shuffle_mean, largest)
    return OverlapMeasures(
        overlap=overlap,
        shuffle_mean=shuffle_mean,
        largest_overlap=largest,
        preservation_index=index,
        overlap_ratio=find_overlap_ratio(overlap, shuffle_mean),
        p_value=find_p_value(overlap, shuffle_overlaps),
        chance_percentile=percentile,
    )


def find_monte_carlo_errors(
    source: SourceShares,
    target: TargetNone,
    cells: Sequence[Sequence[int]],
    resample_count: int,
    generator: random.Random,
) -> MonteCarloErrors:
    """Return the Monte Carlo errors of the preservation index and the overlap ratio.

    Parameters
    ----------
    source
        Where each source node's grounding share comes from.
    target
        Where each source node's translation share comes from.
    cells
        The positions of the nodes of each shuffle cell.
    resample_count
        The number of resamples, at least 2.
    generator
        The random generator of the resampling; each resample draws the
        source's batches, then the target's.

    Returns
    -------
    MonteCarloErrors
        The standard deviation of each measure over the resamples.

    Raises
    ------
    ValueError
        If resample_count is below 2.
    """
    if resample_count < MIN_RESAMPLE_COUNT:
        message = f"at least 2 resamples are needed, not {resample_count}"
        raise ValueError(message)
    indexes = []
    ratios = []
    for _ in range(resample_count):
        core_means = resample_unit_mean(source.core_units, generator)
        grounding_shares = find_grounding_shares(source, core_means)
        core_none = resample_unit_mean(target.core_units, generator)
        translation_shares = find_translation_shares(core_none, target.exact_none)
        overlap = find_overlap(grounding_shares, translation_shares)
        mean = find_shuffle_mean(grounding_shares, translation_shares, cells)
        largest = find_largest_overlap(grounding_shares, translation_shares, cells)
        ratios.append(find_overlap_ratio(overlap, mean))
        if is_index_defined(mean, largest):
            indexes.append(find_preservation_index(overlap, mean, largest))
    index_error = None
    if len(indexes) == resample_count:
        index_error = float(np.std(indexes, ddof=1))
    return MonteCarloErrors(index_error, float(np.std(ratios, ddof=1)))
