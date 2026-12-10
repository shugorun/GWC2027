"""Read the files of one grounding run, and write its summary.

scripts/grounding/02_summarize_grounding_run.py reads sizes.tsv, checks.tsv and
shares.tsv of <results dir>/grounding/<graph>/<share>/
(grounding_io.py) and writes
<results dir>/grounding_summary/<graph>/<share>/summary.tsv: columns name
and value, one row per field of summary.RunSummary, in its order. Sizes,
errors, ratios and the percent have six decimals; a check a random-order
run does not have is written "undefined".
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from defgraph.common.file_io import read_tsv, write_tsv
from defgraph.graph.types import Node, parse_pos
from defgraph.grounding.grounding_io import (
    CHECKS_FILE,
    CHECKS_HEADER,
    SHARES_FILE,
    SHARES_HEADER,
    SIZES_FILE,
    SIZES_HEADER,
)
from defgraph.grounding.summary import CheckRow, RunSummary, ShareRow, SizeRow

STAGE = "grounding_summary"
SUMMARY_FILE = "summary.tsv"
SUMMARY_HEADER = ("name", "value")
# The run files the summary reads.
RUN_FILES = (SIZES_FILE, CHECKS_FILE, SHARES_FILE)


def read_sizes(run_dir: Path) -> list[SizeRow]:
    """Read sizes.tsv of one grounding run.

    Parameters
    ----------
    run_dir
        The folder of the run.

    Returns
    -------
    list[SizeRow]
        One row per snapshot, in file order.
    """
    rows = []
    for values in read_tsv(run_dir / SIZES_FILE, SIZES_HEADER):
        rows.append(
            SizeRow(
                attempt=int(values[0]),
                chain=int(values[1]),
                snapshot=int(values[2]),
                size_before_pruning=int(values[3]),
                size_after_pruning=int(values[4]),
            )
        )
    return rows


def read_checks(run_dir: Path) -> list[CheckRow]:
    """Read checks.tsv of one grounding run.

    Parameters
    ----------
    run_dir
        The folder of the run.

    Returns
    -------
    list[CheckRow]
        One row per check, in file order; none for a random-order run.

    Raises
    ------
    ValueError
        If is_flagged is neither "yes" nor "no".
    """
    rows = []
    for values in read_tsv(run_dir / CHECKS_FILE, CHECKS_HEADER):
        if values[5] not in ("yes", "no"):
            message = f"checks.tsv: is_flagged is {values[5]!r}, not yes or no"
            raise ValueError(message)
        rows.append(
            CheckRow(
                attempt=int(values[0]),
                check=values[1],
                chain=values[2],
                value=float(values[3]),
                limit=float(values[4]),
                is_flagged=values[5] == "yes",
            )
        )
    return rows


def read_share_rows(run_dir: Path) -> list[ShareRow]:
    """Read shares.tsv of one grounding run.

    Parameters
    ----------
    run_dir
        The folder of the run.

    Returns
    -------
    list[ShareRow]
        One row per cycle node, in file order.
    """
    rows = []
    for values in read_tsv(run_dir / SHARES_FILE, SHARES_HEADER):
        rows.append(
            ShareRow(
                component=int(values[0]),
                node=Node(values[1], parse_pos(values[2])),
                share=float(values[3]),
                monte_carlo_error=float(values[4]),
            )
        )
    return rows


def format_summary_value(value: float | int | None) -> str:
    """Write one value of the summary.

    Parameters
    ----------
    value
        A count, a number, or None for a check the run does not have.

    Returns
    -------
    str
        A count as a whole number, a number with six decimals, or
        "undefined".
    """
    if value is None:
        return "undefined"
    if isinstance(value, int):
        return str(value)
    return f"{value:.6f}"


def write_summary(out_dir: Path, summary: RunSummary) -> Path:
    """Write summary.tsv.

    Parameters
    ----------
    out_dir
        The folder of the run's summary; it is made if missing.
    summary
        The summary of the run.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for field in fields(summary):
        rows.append([field.name, format_summary_value(getattr(summary, field.name))])
    path = out_dir / SUMMARY_FILE
    write_tsv(path, SUMMARY_HEADER, rows)
    return path
