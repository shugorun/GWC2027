"""Resampling of batches, for the Monte Carlo error of the comparison's measures.

Nothing here reads or writes a file (docs/comparison.md §2). The
batches of each resampling unit (a Markov chain, or the 40 batches of all
random-order draws) are drawn again with replacement, as many as the unit
has, and every measure is computed again from the means of the drawn
batches. The spread of a measure over the resamples is its Monte Carlo
error. Each unit keeps its own batches, so that a chain that differs from
the others is not hidden.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt


def pool_units(
    batches_by_run: Sequence[npt.NDArray[np.float64]],
) -> list[npt.NDArray[np.float64]]:
    """Put the batches of all runs into one resampling unit.

    Used for random-order draws, which are independent, so that their 40
    batches are resampled together (docs/comparison.md §2).

    Parameters
    ----------
    batches_by_run
        One array of batch rows per run, in run order.

    Returns
    -------
    list[numpy.ndarray]
        One array with every batch row, run by run.
    """
    return [np.vstack(list(batches_by_run))]


def find_unit_mean(units: Sequence[npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
    """Return the mean of every column over all batch rows of all units.

    Every batch holds the same number of snapshots, so this is the mean
    over all snapshots.

    Parameters
    ----------
    units
        One array of batch rows per resampling unit.

    Returns
    -------
    numpy.ndarray
        One mean per column.
    """
    return np.vstack(list(units)).mean(axis=0)


def resample_unit_mean(
    units: Sequence[npt.NDArray[np.float64]], generator: random.Random
) -> npt.NDArray[np.float64]:
    """Draw each unit's batches again with replacement and return the mean.

    Parameters
    ----------
    units
        One array of batch rows per resampling unit.
    generator
        The random generator of the resampling.

    Returns
    -------
    numpy.ndarray
        One mean per column over all drawn batch rows.
    """
    return find_picked_mean(units, draw_batch_picks(units, generator))


def draw_batch_picks(
    units: Sequence[npt.NDArray[np.float64]], generator: random.Random
) -> list[list[int]]:
    """Draw, for each unit, as many of its batch rows as it has, with replacement.

    Parameters
    ----------
    units
        One array of batch rows per resampling unit.
    generator
        The random generator of the resampling; the rows of the first unit
        are drawn first.

    Returns
    -------
    list[list[int]]
        For each unit, the numbers of the drawn rows, in the order drawn.
    """
    picks_by_unit = []
    for batches in units:
        batch_count = batches.shape[0]
        picks = []
        for _ in range(batch_count):
            picks.append(generator.randrange(batch_count))
        picks_by_unit.append(picks)
    return picks_by_unit


def find_picked_mean(
    units: Sequence[npt.NDArray[np.float64]], picks_by_unit: Sequence[Sequence[int]]
) -> npt.NDArray[np.float64]:
    """Return the mean of every column over the drawn batch rows of all units.

    A self comparison applies one draw to both of its sides, whose units
    hold the same batches of the same sets.

    Parameters
    ----------
    units
        One array of batch rows per resampling unit.
    picks_by_unit
        For each unit, the numbers of its drawn rows (draw_batch_picks).

    Returns
    -------
    numpy.ndarray
        One mean per column over all drawn batch rows.

    Raises
    ------
    ValueError
        If the draw is not one of these units: another number of units, or
        of rows drawn in a unit.
    """
    if len(picks_by_unit) != len(units):
        message = f"{len(picks_by_unit)} draws for {len(units)} units"
        raise ValueError(message)
    total = np.zeros(units[0].shape[1], dtype=np.float64)
    row_count = 0
    for batches, picks in zip(units, picks_by_unit, strict=True):
        if len(picks) != batches.shape[0]:
            message = f"{len(picks)} rows drawn from a unit of {batches.shape[0]}"
            raise ValueError(message)
        total += batches[list(picks)].sum(axis=0)
        row_count += len(picks)
    return total / row_count
