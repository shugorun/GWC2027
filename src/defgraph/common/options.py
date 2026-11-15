"""Readers of command-line options that every script shares."""

from __future__ import annotations

import argparse


def read_count(text: str) -> int:
    """Read a whole number of at least 1, such as a number of workers or sweeps.

    A count of 0 or below would only fail late in a run, after files have
    been changed, or would give empty batches and results of nan.

    Parameters
    ----------
    text
        The option's text.

    Returns
    -------
    int
        The count.

    Raises
    ------
    argparse.ArgumentTypeError
        If the count is below 1.
    """
    count = int(text)
    if count < 1:
        message = f"must be at least 1, not {count}"
        raise argparse.ArgumentTypeError(message)
    return count
