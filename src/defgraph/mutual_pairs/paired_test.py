"""Compare two shares measured on the same pairs by a 95% interval.

Nothing here reads or writes a file. Each pair is kept or not in a first
graph and in a second graph, so the two shares of kept pairs are paired.
Only the pairs kept in one graph alone tell the shares apart. The
difference of the shares gets a 95% interval from the normal
approximation of a paired difference of proportions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# The 97.5th percentile of the standard normal distribution.
NORMAL_QUANTILE_975 = 1.96


@dataclass(frozen=True, slots=True)
class PairedTest:
    """The difference of two paired shares and its 95% interval.

    The difference is the first share minus the second.
    """

    difference: float
    lower: float
    upper: float


def find_difference_interval(
    first_only_count: int, second_only_count: int, pair_count: int
) -> tuple[float, float, float]:
    """Return the paired difference of two shares and its 95% interval.

    With b = first_only_count, c = second_only_count and n = pair_count,
    the difference is (b - c) / n and its variance
    (b + c - (b - c)^2 / n) / n^2, the variance of a mean of n values of
    1 (kept in the first graph only), -1 (in the second only) and 0.

    Parameters
    ----------
    first_only_count
        The pairs kept in the first graph and not in the second.
    second_only_count
        The pairs kept in the second graph and not in the first.
    pair_count
        All the pairs the shares are taken over, at least 1.

    Returns
    -------
    tuple[float, float, float]
        The difference, then the lower and upper ends of its interval.

    Raises
    ------
    ValueError
        If pair_count is below 1 or below the pairs kept in one graph only.
    """
    if pair_count < max(1, first_only_count + second_only_count):
        message = f"{pair_count} pairs cannot hold {first_only_count} and"
        message += f" {second_only_count} pairs kept in one graph only"
        raise ValueError(message)
    gap = first_only_count - second_only_count
    difference = gap / pair_count
    variance = (first_only_count + second_only_count - gap**2 / pair_count) / (
        pair_count**2
    )
    half_width = NORMAL_QUANTILE_975 * math.sqrt(variance)
    return difference, difference - half_width, difference + half_width


def compare_paired_shares(
    first_only_count: int, second_only_count: int, pair_count: int
) -> PairedTest | None:
    """Compare the shares of pairs kept in two graphs, over the same pairs.

    Parameters
    ----------
    first_only_count
        The pairs kept in the first graph and not in the second.
    second_only_count
        The pairs kept in the second graph and not in the first.
    pair_count
        All the pairs the shares are taken over.

    Returns
    -------
    PairedTest | None
        The difference and its interval; None when there is no pair, so
        that no share is defined.
    """
    if pair_count == 0:
        return None
    difference, lower, upper = find_difference_interval(
        first_only_count, second_only_count, pair_count
    )
    return PairedTest(difference=difference, lower=lower, upper=upper)
