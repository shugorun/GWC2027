"""How closely grounding shares agree with the minimum-set share.

Nothing here reads or writes a file. On each sampled subgraph, a kind of
grounding share is compared with the minimum-set share by the Pearson
correlation over the subgraph's nodes (not defined when either share is
the same at every node), the mean absolute difference, and its mean set
size divided by the size of a minimum grounding set. A size range is
summarized by the median and the 10th percentile of the correlations
(numpy's linear interpolation), the mean of the mean absolute
differences, and the mean size ratio; subgraphs whose correlation is not
defined are counted and left out of the correlations only.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SubgraphAgreement:
    """One kind of grounding share against the minimum-set share on one subgraph.

    correlation is None when it is not defined.
    """

    correlation: float | None
    mean_absolute_difference: float
    size_ratio: float


@dataclass(frozen=True, slots=True)
class RangeSummary:
    """The agreement over the subgraphs of one size range.

    The correlations summarized are the defined ones; their median and
    10th percentile are None when no subgraph has one.
    """

    subgraph_count: int
    undefined_correlation_count: int
    median_correlation: float | None
    tenth_percentile_correlation: float | None
    mean_absolute_difference: float
    mean_size_ratio: float


def find_correlation(first: Sequence[float], second: Sequence[float]) -> float | None:
    """Return the Pearson correlation of two sequences, or None when not defined.

    Parameters
    ----------
    first
        One value per node.
    second
        Another value per node, in the same order.

    Returns
    -------
    float | None
        The correlation, from -1 to 1; None when either sequence has the
        same value everywhere.
    """
    first_mean = statistics.fmean(first)
    second_mean = statistics.fmean(second)
    products = 0.0
    first_squares = 0.0
    second_squares = 0.0
    for first_value, second_value in zip(first, second, strict=True):
        products += (first_value - first_mean) * (second_value - second_mean)
        first_squares += (first_value - first_mean) ** 2
        second_squares += (second_value - second_mean) ** 2
    if first_squares == 0 or second_squares == 0:
        return None
    return products / math.sqrt(first_squares * second_squares)


def find_mean_absolute_difference(
    first: Sequence[float], second: Sequence[float]
) -> float:
    """Return the mean absolute difference of two sequences.

    Parameters
    ----------
    first
        One value per node.
    second
        Another value per node, in the same order.

    Returns
    -------
    float
        The mean of the absolute differences.
    """
    total = 0.0
    for first_value, second_value in zip(first, second, strict=True):
        total += abs(first_value - second_value)
    return total / len(first)


def measure_subgraph(
    shares: Sequence[float],
    minimum_set_shares: Sequence[float],
    mean_size: float,
    minimum_size: int,
) -> SubgraphAgreement:
    """Compare one kind of grounding share with the minimum-set share on a subgraph.

    Parameters
    ----------
    shares
        The kind's grounding share of each node.
    minimum_set_shares
        The minimum-set share of each node.
    mean_size
        The mean size of the kind's grounding sets.
    minimum_size
        The size of a minimum grounding set.

    Returns
    -------
    SubgraphAgreement
        The correlation, the mean absolute difference and the size ratio.
    """
    return SubgraphAgreement(
        correlation=find_correlation(shares, minimum_set_shares),
        mean_absolute_difference=find_mean_absolute_difference(
            shares, minimum_set_shares
        ),
        size_ratio=mean_size / minimum_size,
    )


def summarize_size_range(agreements: Sequence[SubgraphAgreement]) -> RangeSummary:
    """Summarize the agreement over the subgraphs of one size range.

    Parameters
    ----------
    agreements
        One per subgraph; at least one.

    Returns
    -------
    RangeSummary
        The counts, the median and 10th percentile of the defined
        correlations, and the means of the other two measures.

    Raises
    ------
    ValueError
        If there is no subgraph.
    """
    if not agreements:
        message = "no subgraph to summarize"
        raise ValueError(message)
    correlations = []
    differences = []
    ratios = []
    for agreement in agreements:
        if agreement.correlation is not None:
            correlations.append(agreement.correlation)
        differences.append(agreement.mean_absolute_difference)
        ratios.append(agreement.size_ratio)
    median = None
    tenth = None
    if correlations:
        median = float(np.quantile(correlations, 0.5))
        tenth = float(np.quantile(correlations, 0.1))
    return RangeSummary(
        subgraph_count=len(agreements),
        undefined_correlation_count=len(agreements) - len(correlations),
        median_correlation=median,
        tenth_percentile_correlation=tenth,
        mean_absolute_difference=statistics.fmean(differences),
        mean_size_ratio=statistics.fmean(ratios),
    )


def find_group_means(
    groups: Sequence[str], differences: Sequence[float]
) -> dict[str, tuple[int, float]]:
    """Return the number of nodes and the mean difference of each group.

    Parameters
    ----------
    groups
        The group of each node, such as its part of speech.
    differences
        Each node's grounding share minus its minimum-set share.

    Returns
    -------
    dict[str, tuple[int, float]]
        For each group, sorted, its number of nodes and their mean
        difference.
    """
    values_by_group: dict[str, list[float]] = {}
    for group, difference in zip(groups, differences, strict=True):
        values_by_group.setdefault(group, []).append(difference)
    means = {}
    for group in sorted(values_by_group):
        values = values_by_group[group]
        means[group] = (len(values), statistics.fmean(values))
    return means
