"""The four checks of every Markov chain run (docs/grounding.md §3).

Nothing here reads or writes a file. The checks are necessary conditions
for the chains to have forgotten how they began and to have settled; they
cannot prove it.

1. Drift in one chain: the mean set size of the second half of its
   snapshots minus that of the first half, divided by its standard error
   from 20 batch means in each half.
2. Drift over all chains: the mean of those differences over the chains,
   divided by its standard error over the chains.
3. Between-start ratio: the mean squared difference of node shares between
   chains that began in different ways, divided by that between chains
   that began in the same way.
4. A chain far from the others: each chain's mean squared distance of node
   shares to the mean of the other chains, divided by the median of these
   distances.

Checks 1 and 2 are applied to the set size before and after pruning.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from defgraph.grounding.chains import ChainRun

DRIFT_LIMIT = 4.0
BETWEEN_START_LIMIT = 1.1
FAR_CHAIN_LIMIT = 1.5
BATCHES_PER_HALF = 20
SIZE_SERIES = ("before_pruning", "after_pruning")


@dataclass(frozen=True, slots=True)
class CheckResult:
    """The value of one check, where it applies, and whether it flags.

    chain is the chain number as text, or "all" for a check of all chains.
    """

    check: str
    chain: str
    value: float
    limit: float
    is_flagged: bool


def find_half_difference(sizes: npt.NDArray[np.int64]) -> tuple[float, float]:
    """Return the second-half mean minus the first-half mean, and its error.

    Parameters
    ----------
    sizes
        A chain's set sizes, one per snapshot, in order; their number must
        be a multiple of twice BATCHES_PER_HALF.

    Returns
    -------
    tuple[float, float]
        The difference, and its standard error from the batch means of each
        half.

    Raises
    ------
    ValueError
        If the sizes cannot be cut into equal batches.
    """
    if len(sizes) % (2 * BATCHES_PER_HALF) != 0:
        message = f"{len(sizes)} sizes do not make {2 * BATCHES_PER_HALF} batches"
        raise ValueError(message)
    halves = np.split(sizes.astype(np.float64), 2)
    first = halves[0].reshape(BATCHES_PER_HALF, -1).mean(axis=1)
    second = halves[1].reshape(BATCHES_PER_HALF, -1).mean(axis=1)
    variance = first.var(ddof=1) / BATCHES_PER_HALF
    variance += second.var(ddof=1) / BATCHES_PER_HALF
    return float(second.mean() - first.mean()), math.sqrt(variance)


def divide(numerator: float, denominator: float) -> float:
    """Divide, giving 0 for 0 / 0 and infinity for a positive number over 0.

    Parameters
    ----------
    numerator
        The number divided.
    denominator
        The number divided by; it is never below 0 here.

    Returns
    -------
    float
        The quotient, with the two cases of a zero denominator decided so
        that a check flags exactly when something moved.
    """
    if denominator > 0:
        return numerator / denominator
    if numerator == 0:
        return 0.0
    return math.copysign(math.inf, numerator)


def check_drift(runs: list[ChainRun]) -> list[CheckResult]:
    """Run checks 1 and 2 on both size series.

    Parameters
    ----------
    runs
        The chains of one graph and grounding share, in chain order.

    Returns
    -------
    list[CheckResult]
        For each size series, one result per chain and one for all chains.
    """
    results = []
    for series in SIZE_SERIES:
        differences = []
        for chain, run in enumerate(runs):
            sizes = getattr(run, f"sizes_{series}")
            difference, error = find_half_difference(sizes)
            differences.append(difference)
            value = divide(difference, error)
            flagged = abs(value) > DRIFT_LIMIT
            results.append(
                CheckResult(f"drift_{series}", str(chain), value, DRIFT_LIMIT, flagged)
            )
        spread = float(np.std(differences, ddof=1)) / math.sqrt(len(differences))
        value = divide(float(np.mean(differences)), spread)
        flagged = abs(value) > DRIFT_LIMIT
        results.append(
            CheckResult(f"drift_{series}", "all", value, DRIFT_LIMIT, flagged)
        )
    return results


def find_between_start_ratio(
    chain_shares: npt.NDArray[np.float64], starts: list[str]
) -> float:
    """Return the between-start ratio of chains with the given ways to start.

    Parameters
    ----------
    chain_shares
        One row of node shares per chain.
    starts
        The way each chain began.

    Returns
    -------
    float
        Mean squared difference between chains that began differently,
        divided by that between chains that began the same way.
    """
    same = []
    different = []
    for first, second in itertools.combinations(range(len(starts)), 2):
        gap = float(np.mean((chain_shares[first] - chain_shares[second]) ** 2))
        if starts[first] == starts[second]:
            same.append(gap)
        else:
            different.append(gap)
    return divide(float(np.mean(different)), float(np.mean(same)))


def find_far_chain_ratios(chain_shares: npt.NDArray[np.float64]) -> list[float]:
    """Return how far each chain is from the others, over the median of these distances.

    Parameters
    ----------
    chain_shares
        One row of node shares per chain.

    Returns
    -------
    list[float]
        For each chain, its mean squared distance to the mean of the other
        chains, divided by the median of these distances over the chains.
    """
    distances = []
    for chain in range(chain_shares.shape[0]):
        others = np.delete(chain_shares, chain, axis=0).mean(axis=0)
        distances.append(float(np.mean((chain_shares[chain] - others) ** 2)))
    median = float(np.median(distances))
    ratios = []
    for distance in distances:
        ratios.append(divide(distance, median))
    return ratios


def check_shares(
    chain_shares: npt.NDArray[np.float64], starts: list[str]
) -> list[CheckResult]:
    """Run checks 3 and 4 on the chains' node shares.

    Parameters
    ----------
    chain_shares
        One row of node shares per chain.
    starts
        The way each chain began.

    Returns
    -------
    list[CheckResult]
        The between-start ratio for all chains, and the far-chain ratio of
        each chain.
    """
    ratio = find_between_start_ratio(chain_shares, starts)
    results = [
        CheckResult(
            "between_start_ratio",
            "all",
            ratio,
            BETWEEN_START_LIMIT,
            ratio > BETWEEN_START_LIMIT,
        )
    ]
    for chain, far_ratio in enumerate(find_far_chain_ratios(chain_shares)):
        flagged = far_ratio > FAR_CHAIN_LIMIT
        results.append(
            CheckResult(
                "far_chain_ratio", str(chain), far_ratio, FAR_CHAIN_LIMIT, flagged
            )
        )
    return results
