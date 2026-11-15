"""Checks that the grounding files a comparison reads belong to its graph.

Nothing here reads or writes a file. The comparison finds the Core, the
other components and their exact shares again from the graph; the
grounding files must agree with them, or the files belong to another graph
or another run and the comparison stops.
"""

from __future__ import annotations

from defgraph.comparison.directions import Language
from defgraph.comparison.resampling import find_unit_mean
from defgraph.graph.types import Node

# shares.tsv holds six decimals, so a share read back may differ from the
# one computed by up to 0.0000005, plus rounding of the computation itself.
SHARE_TOLERANCE = 1e-6


def check_core_nodes(file_nodes: tuple[Node, ...], language: Language) -> None:
    """Raise unless core_nodes.tsv lists the Core found from the graph, in order.

    Parameters
    ----------
    file_nodes
        The nodes of core_nodes.tsv, in number order.
    language
        The graph's comparison data, with the Core numbers it found.

    Raises
    ------
    ValueError
        If the nodes or their numbers differ.
    """
    expected: list[Node | None] = [None] * len(language.core_numbers)
    for node, number in language.core_numbers.items():
        expected[number] = node
    if list(file_nodes) != expected:
        message = "core_nodes.tsv does not list the Core of the graph in order"
        raise ValueError(message)


def check_checked_attempt(
    checked_attempt: int, snapshot_attempt: int, *, is_chains: bool
) -> None:
    """Raise unless checks.tsv's last attempt is the one whose snapshots are used.

    Parameters
    ----------
    checked_attempt
        The last attempt in checks.tsv, or 0 when it has no check.
    snapshot_attempt
        The last attempt whose snapshots are saved.
    is_chains
        True for Markov chains, whose every attempt is checked; False for
        random-order draws, which have no check.

    Raises
    ------
    ValueError
        If a chain run's checks belong to another attempt than its
        snapshots, or random-order draws have checks.
    """
    if not is_chains and checked_attempt != 0:
        message = (
            f"random-order draws have checks in checks.tsv (attempt"
            f" {checked_attempt}); they should have none"
        )
        raise ValueError(message)
    if is_chains and checked_attempt != snapshot_attempt:
        message = (
            f"checks.tsv ends at attempt {checked_attempt}, but the snapshots"
            f" used are of attempt {snapshot_attempt}"
        )
        raise ValueError(message)


def check_shares_file(file_shares: dict[Node, float], language: Language) -> None:
    """Raise unless shares.tsv agrees with the shares found from the snapshots.

    Parameters
    ----------
    file_shares
        The share of each node in shares.tsv.
    language
        The graph's comparison data.

    Raises
    ------
    ValueError
        If shares.tsv lists other nodes than the Core and the other
        components, or a share differs by more than SHARE_TOLERANCE from
        the mean of the snapshots (Core) or the exact share (elsewhere).
    """
    computed = {}
    core_means = find_unit_mean(language.core_units).tolist()
    for node, number in language.core_numbers.items():
        computed[node] = core_means[number]
    for node, share in language.exact_shares.items():
        computed[node] = float(share)
    if set(computed) != set(file_shares):
        message = "shares.tsv lists other nodes than the graph's components"
        raise ValueError(message)
    for node, share in computed.items():
        if abs(share - file_shares[node]) > SHARE_TOLERANCE:
            message = f"shares.tsv gives {file_shares[node]} for {node}, not {share}"
            raise ValueError(message)
