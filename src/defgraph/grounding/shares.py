"""Grounding shares of the Core and their Monte Carlo errors, from snapshots.

Nothing here reads or writes a file. A node's share is the share of all
snapshots whose set holds it. The snapshots of each run are cut into equal
batches in the order they were taken; the Monte Carlo error is the spread
of the batch means divided by the square root of their number. A batch is
much longer than the time a chain takes to forget a snapshot, so batch
means are nearly independent even when snapshots in a row are alike.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from defgraph.grounding.chains import ChainRun


@dataclass(frozen=True, slots=True)
class ShareEstimate:
    """The estimated grounding share of every node of the Core and its error.

    Item i of each array belongs to node i as index_graph(core) numbers it.
    """

    shares: npt.NDArray[np.float64]
    errors: npt.NDArray[np.float64]


def unpack_snapshots(run: ChainRun, node_count: int) -> npt.NDArray[np.uint8]:
    """Return one row per snapshot, with 1 for each node in its set.

    Parameters
    ----------
    run
        One run's snapshots, as packed bits.
    node_count
        The number of nodes of the Core.

    Returns
    -------
    numpy.ndarray
        snapshot_count rows of node_count flags.
    """
    return np.unpackbits(run.snapshots, axis=1)[:, :node_count]


def find_batch_shares(
    runs: list[ChainRun], node_count: int, batches_per_run: int
) -> npt.NDArray[np.float64]:
    """Return each node's share in every batch of every run.

    Parameters
    ----------
    runs
        The runs, each with a number of snapshots that batches_per_run
        divides.
    node_count
        The number of nodes of the Core.
    batches_per_run
        How many equal batches each run's snapshots are cut into.

    Returns
    -------
    numpy.ndarray
        One row per batch, run by run and in order within a run; one column
        per node.

    Raises
    ------
    ValueError
        If a run's snapshots cannot be cut into equal batches.
    """
    rows = []
    for run in runs:
        snapshot_count = run.snapshots.shape[0]
        if snapshot_count % batches_per_run != 0:
            message = (
                f"{snapshot_count} snapshots do not make {batches_per_run} batches"
            )
            raise ValueError(message)
        in_set = unpack_snapshots(run, node_count)
        for batch in np.split(in_set, batches_per_run):
            rows.append(batch.mean(axis=0))
    return np.array(rows, dtype=np.float64)


def estimate_shares(batch_shares: npt.NDArray[np.float64]) -> ShareEstimate:
    """Average the batch shares, and take their Monte Carlo error from their spread.

    Parameters
    ----------
    batch_shares
        One row per batch, one column per node, as find_batch_shares gives.

    Returns
    -------
    ShareEstimate
        The mean over batches, and the standard deviation of the batch
        means divided by the square root of the number of batches.
    """
    batch_count = batch_shares.shape[0]
    errors = batch_shares.std(axis=0, ddof=1) / np.sqrt(batch_count)
    return ShareEstimate(batch_shares.mean(axis=0), errors)


def find_run_shares(runs: list[ChainRun], node_count: int) -> npt.NDArray[np.float64]:
    """Return each run's own share of every node.

    Parameters
    ----------
    runs
        The runs.
    node_count
        The number of nodes of the Core.

    Returns
    -------
    numpy.ndarray
        One row per run, one column per node.
    """
    rows = []
    for run in runs:
        rows.append(unpack_snapshots(run, node_count).mean(axis=0))
    return np.array(rows, dtype=np.float64)
