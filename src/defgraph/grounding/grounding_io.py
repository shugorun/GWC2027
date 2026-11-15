"""Write the files of the grounding shares of one graph.

Every file is written whole or not at all (a partial file moved into
place). TSV files follow defgraph.common.file_io.write_tsv. The snapshots
of each chain are saved as numpy's .npy format without pickle, one row of
packed bits per snapshot (numpy.packbits), bit i set when node i of
core_nodes.tsv is in the set; this is the one exception to TSV, since the
sets of all snapshots would take about 0.7 GB as text per graph.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np
import numpy.typing as npt

from defgraph.common.file_io import partial_path, remove_partial_files, write_tsv
from defgraph.graph.types import IndexedGraph, Node
from defgraph.grounding.chain_checks import CheckResult
from defgraph.grounding.runs import Attempt

STAGE = "grounding"
SHARES_FILE = "shares.tsv"
CORE_NODES_FILE = "core_nodes.tsv"
SIZES_FILE = "sizes.tsv"
CHECKS_FILE = "checks.tsv"
SHARES_HEADER = ("component", "lemma", "pos", "share", "monte_carlo_error")
CORE_NODES_HEADER = ("number", "lemma", "pos")
SIZES_HEADER = (
    "attempt",
    "chain",
    "snapshot",
    "size_before_pruning",
    "size_after_pruning",
)
CHECKS_HEADER = ("attempt", "check", "chain", "value", "limit", "is_flagged")


def format_number(value: float | Fraction) -> str:
    """Write a share, an error or a check value with six decimals.

    Parameters
    ----------
    value
        The number; an infinite check value is written "inf".

    Returns
    -------
    str
        The number as text.
    """
    return f"{float(value):.6f}"


def write_shares(
    out_dir: Path, rows: Iterable[tuple[int, Node, float | Fraction, float]]
) -> Path:
    """Write shares.tsv: the grounding share of every node of every component.

    Parameters
    ----------
    out_dir
        The folder of this grounding share; it is made if it is missing.
    rows
        (component number, node, share, Monte Carlo error), the Core as
        component 0, in the order of components.tsv: by component, then in
        the order of nodes.tsv.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SHARES_FILE
    write_tsv(path, SHARES_HEADER, _make_share_rows(rows))
    return path


def _make_share_rows(
    rows: Iterable[tuple[int, Node, float | Fraction, float]],
) -> Iterator[list[str]]:
    for component, node, share, error in rows:
        yield [
            str(component),
            node.lemma,
            node.pos,
            format_number(share),
            format_number(error),
        ]


def write_core_nodes(out_dir: Path, core: IndexedGraph) -> Path:
    """Write core_nodes.tsv: which node each bit of a snapshot stands for.

    Parameters
    ----------
    out_dir
        The folder of this grounding share.
    core
        The Core, numbered as index_graph numbers it.

    Returns
    -------
    Path
        The file written, one row per node in number order.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CORE_NODES_FILE
    rows = []
    for number, node in enumerate(core.nodes):
        rows.append([str(number), node.lemma, node.pos])
    write_tsv(path, CORE_NODES_HEADER, rows)
    return path


def write_snapshots(
    out_dir: Path, attempt: int, chain: int, snapshots: npt.NDArray[np.uint8]
) -> Path:
    """Write one chain's snapshots as core_snapshots_attempt<a>_chain<c>.npy.

    Parameters
    ----------
    out_dir
        The folder of this grounding share.
    attempt
        1, or 2 for a repeat.
    chain
        The chain (or group of draws) number.
    snapshots
        One row of packed bits per snapshot.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"core_snapshots_attempt{attempt}_chain{chain}.npy"
    with partial_path(path).open("wb") as file:
        np.save(file, snapshots, allow_pickle=False)
    partial_path(path).replace(path)
    return path


def write_sizes(out_dir: Path, attempts: list[Attempt]) -> Path:
    """Write sizes.tsv: the set size of every snapshot before and after pruning.

    Parameters
    ----------
    out_dir
        The folder of this grounding share.
    attempts
        Every attempt, in order.

    Returns
    -------
    Path
        The file written, by attempt, chain and snapshot.
    """
    rows = []
    for attempt in attempts:
        for chain, run in enumerate(attempt.runs):
            sizes = zip(run.sizes_before_pruning, run.sizes_after_pruning, strict=True)
            for snapshot, (before, after) in enumerate(sizes):
                rows.append(
                    [
                        str(attempt.attempt),
                        str(chain),
                        str(snapshot),
                        str(before),
                        str(after),
                    ]
                )
    path = out_dir / SIZES_FILE
    write_tsv(path, SIZES_HEADER, rows)
    return path


def write_checks(out_dir: Path, attempts: list[Attempt]) -> Path:
    """Write checks.tsv: every check of every attempt.

    Parameters
    ----------
    out_dir
        The folder of this grounding share.
    attempts
        Every attempt, in order.

    Returns
    -------
    Path
        The file written, by attempt and then in the order the checks run.
    """
    rows = []
    for attempt in attempts:
        for result in attempt.checks:
            rows.append(_make_check_row(attempt.attempt, result))
    path = out_dir / CHECKS_FILE
    write_tsv(path, CHECKS_HEADER, rows)
    return path


def _make_check_row(attempt: int, result: CheckResult) -> list[str]:
    flag = "yes" if result.is_flagged else "no"
    value = format_number(result.value)
    return [
        str(attempt),
        result.check,
        result.chain,
        value,
        format_number(result.limit),
        flag,
    ]


def clear_old_outputs(out_dir: Path) -> int:
    """Delete the snapshot files and partial files an earlier run left.

    A new run writes the snapshots of its own attempts only, so snapshots
    of an earlier run (an attempt 2 that this run does not make, say) must
    not stay beside its other files.

    Parameters
    ----------
    out_dir
        The folder of this grounding share; it need not exist.

    Returns
    -------
    int
        How many files were deleted.
    """
    removed_count = remove_partial_files(out_dir)
    if not out_dir.is_dir():
        return removed_count
    for path in sorted(out_dir.glob("core_snapshots_attempt*_chain*.npy")):
        path.unlink()
        removed_count += 1
    return removed_count
