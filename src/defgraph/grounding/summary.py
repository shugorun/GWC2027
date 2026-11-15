"""A summary of one grounding run: its set sizes, checks and Monte Carlo errors.

Nothing here reads or writes a file. The sets of a run are drawn in the
Core. The grounding set of the whole graph is drawn component by
component, so its mean size is the Core's mean set size plus the sum of
the grounding shares of the nodes of the other components, which are
exact. Only the last attempt of a run counts: the earlier ones were
flagged and repeated.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from defgraph.graph.types import Node

# The component number of the Core in shares.tsv.
CORE_COMPONENT = 0
DRIFT_CHECKS = ("drift_before_pruning", "drift_after_pruning")
# Every check a run of Markov chains writes for each attempt.
CHAIN_CHECKS = (*DRIFT_CHECKS, "between_start_ratio", "far_chain_ratio")


@dataclass(frozen=True, slots=True)
class SizeRow:
    """One snapshot of sizes.tsv."""

    attempt: int
    chain: int
    snapshot: int
    size_before_pruning: int
    size_after_pruning: int


@dataclass(frozen=True, slots=True)
class CheckRow:
    """One check of checks.tsv; chain is a chain number, or "all" for all chains."""

    attempt: int
    check: str
    chain: str
    value: float
    limit: float
    is_flagged: bool


@dataclass(frozen=True, slots=True)
class ShareRow:
    """One cycle node of shares.tsv, with the number of its component."""

    component: int
    node: Node
    share: float
    monte_carlo_error: float


@dataclass(frozen=True, slots=True)
class RunSummary:
    """The summary of one run, in the order summary.tsv writes it.

    The values of the checks are None for a random-order run, which has
    no checks.
    """

    attempt: int
    chain_count: int
    set_count: int
    core_mean_set_size: float
    other_component_set_size: float
    whole_graph_mean_set_size: float
    other_component_percent: float
    core_node_count: int
    median_monte_carlo_error: float
    largest_monte_carlo_error: float
    largest_drift: float | None
    between_start_ratio: float | None
    largest_far_chain_ratio: float | None
    flagged_check_count: int


def find_last_attempt(sizes: Sequence[SizeRow]) -> int:
    """Return the number of the last attempt of a run.

    Parameters
    ----------
    sizes
        The rows of sizes.tsv.

    Returns
    -------
    int
        The largest attempt number.

    Raises
    ------
    ValueError
        If there is no row.
    """
    if not sizes:
        message = "sizes.tsv has no row"
        raise ValueError(message)
    last_attempt = 0
    for row in sizes:
        last_attempt = max(last_attempt, row.attempt)
    return last_attempt


def find_mean_set_size(sizes: Sequence[SizeRow], attempt: int) -> float:
    """Return the mean size after pruning of the sets of one attempt.

    Parameters
    ----------
    sizes
        The rows of sizes.tsv.
    attempt
        The attempt.

    Returns
    -------
    float
        The mean of size_after_pruning over the attempt's rows.
    """
    total = 0
    count = 0
    for row in sizes:
        if row.attempt == attempt:
            total += row.size_after_pruning
            count += 1
    return total / count


def count_chains(sizes: Sequence[SizeRow], attempt: int) -> int:
    """Return the number of chains of one attempt.

    Parameters
    ----------
    sizes
        The rows of sizes.tsv.
    attempt
        The attempt.

    Returns
    -------
    int
        The number of distinct chains among the attempt's rows.
    """
    chains = set()
    for row in sizes:
        if row.attempt == attempt:
            chains.add(row.chain)
    return len(chains)


def count_sets(sizes: Sequence[SizeRow], attempt: int) -> int:
    """Return the number of sets of one attempt.

    Parameters
    ----------
    sizes
        The rows of sizes.tsv.
    attempt
        The attempt.

    Returns
    -------
    int
        The number of the attempt's rows.
    """
    count = 0
    for row in sizes:
        if row.attempt == attempt:
            count += 1
    return count


def sum_other_component_shares(shares: Sequence[ShareRow]) -> float:
    """Return the sum of the grounding shares of the nodes outside the Core.

    Parameters
    ----------
    shares
        The rows of shares.tsv.

    Returns
    -------
    float
        The mean number of nodes outside the Core in a grounding set of
        the whole graph.
    """
    total = 0.0
    for row in shares:
        if row.component != CORE_COMPONENT:
            total += row.share
    return total


def list_core_errors(shares: Sequence[ShareRow]) -> list[float]:
    """Return the Monte Carlo errors of the Core nodes.

    Parameters
    ----------
    shares
        The rows of shares.tsv.

    Returns
    -------
    list[float]
        The error of each Core node, in file order.

    Raises
    ------
    ValueError
        If no row is a Core node.
    """
    errors = []
    for row in shares:
        if row.component == CORE_COMPONENT:
            errors.append(row.monte_carlo_error)
    if not errors:
        message = "shares.tsv has no Core node"
        raise ValueError(message)
    return errors


def select_attempt_checks(checks: Sequence[CheckRow], attempt: int) -> list[CheckRow]:
    """Return the checks of one attempt.

    Parameters
    ----------
    checks
        The rows of checks.tsv.
    attempt
        The attempt.

    Returns
    -------
    list[CheckRow]
        The attempt's rows, in file order.
    """
    selected = []
    for row in checks:
        if row.attempt == attempt:
            selected.append(row)
    return selected


def check_attempt_checks(
    checks: Sequence[CheckRow], attempt_checks: Sequence[CheckRow], attempt: int
) -> None:
    """Raise unless the run has no check at all or the attempt has every check.

    A random-order run writes no check. A run of Markov chains writes every
    check of CHAIN_CHECKS for each attempt; a check missing from the last
    attempt means a cut or mixed checks.tsv.

    Parameters
    ----------
    checks
        The rows of checks.tsv.
    attempt_checks
        Those of the last attempt.
    attempt
        The last attempt.

    Raises
    ------
    ValueError
        If checks.tsv has rows but the last attempt lacks a check of
        CHAIN_CHECKS.
    """
    if not checks:
        return
    present = set()
    for row in attempt_checks:
        present.add(row.check)
    missing = []
    for check in CHAIN_CHECKS:
        if check not in present:
            missing.append(check)
    if missing:
        message = f"checks.tsv: attempt {attempt} has no {', '.join(missing)}"
        raise ValueError(message)


def find_largest_drift(checks: Sequence[CheckRow]) -> float | None:
    """Return the largest absolute drift of one attempt's checks.

    Parameters
    ----------
    checks
        The checks of one attempt.

    Returns
    -------
    float | None
        The largest absolute value of the drift checks, of single chains
        and of all chains, before and after pruning; None without drift
        checks.
    """
    drifts = []
    for row in checks:
        if row.check in DRIFT_CHECKS:
            drifts.append(abs(row.value))
    if not drifts:
        return None
    return max(drifts)


def find_largest_check(checks: Sequence[CheckRow], check: str) -> float | None:
    """Return the largest value of one check over the rows of one attempt.

    Parameters
    ----------
    checks
        The checks of one attempt.
    check
        The name of the check, such as "far_chain_ratio".

    Returns
    -------
    float | None
        The largest value, None when the attempt has no such check.
    """
    values = []
    for row in checks:
        if row.check == check:
            values.append(row.value)
    if not values:
        return None
    return max(values)


def summarize_run(
    sizes: Sequence[SizeRow],
    checks: Sequence[CheckRow],
    shares: Sequence[ShareRow],
) -> RunSummary:
    """Summarize one grounding run.

    Parameters
    ----------
    sizes
        The rows of sizes.tsv.
    checks
        The rows of checks.tsv, none for a random-order run.
    shares
        The rows of shares.tsv.

    Returns
    -------
    RunSummary
        The summary of the last attempt.
    """
    attempt = find_last_attempt(sizes)
    core_mean_size = find_mean_set_size(sizes, attempt)
    other_size = sum_other_component_shares(shares)
    whole_mean_size = core_mean_size + other_size
    errors = list_core_errors(shares)
    attempt_checks = select_attempt_checks(checks, attempt)
    check_attempt_checks(checks, attempt_checks, attempt)
    flagged_count = 0
    for row in attempt_checks:
        flagged_count += row.is_flagged
    return RunSummary(
        attempt=attempt,
        chain_count=count_chains(sizes, attempt),
        set_count=count_sets(sizes, attempt),
        core_mean_set_size=core_mean_size,
        other_component_set_size=other_size,
        whole_graph_mean_set_size=whole_mean_size,
        other_component_percent=100 * other_size / whole_mean_size,
        core_node_count=len(errors),
        median_monte_carlo_error=statistics.median(errors),
        largest_monte_carlo_error=max(errors),
        largest_drift=find_largest_drift(attempt_checks),
        between_start_ratio=find_largest_check(attempt_checks, "between_start_ratio"),
        largest_far_chain_ratio=find_largest_check(attempt_checks, "far_chain_ratio"),
        flagged_check_count=flagged_count,
    )
