"""Write the contributions by group and the cell sizes of a comparison.

scripts/comparison/08_describe_comparison_cells.py writes into
<results dir>/comparison/<comparison>/<share>/cells/:

- contributions.tsv: one row per direction (the comparison's first, then
  its second), analysis (the comparison's own, then the cell rules), and
  group of cell_descriptions.group_contributions (sorted by grouping and
  group). Columns: direction, analysis, band_count, then those of
  GROUP_HEADER: grouping, group, node_count, grounding_share_sum,
  contribution_sum, contribution_over_grounding_share_sum (the group's
  contributions over the sum of all kept nodes' grounding shares, so that
  the groups of a grouping add up to the overlap minus its shuffle mean),
  mean_translation_share, mean_cell_mean_translation_share,
  zero_translation_share_count, node_share (the group's nodes over all
  kept nodes), mean_grounding_share, and mean_excess_translation_share
  (the mean translation share minus the mean of the cells' mean
  translation shares).
- cell_sizes.tsv: one row per direction and analysis, in the same order.
  Columns: direction, analysis, band_count, node_count, cell_count,
  median_cell_size, median_node_cell_size, largest_cell_size,
  single_node_cell_node_count, single_node_cell_node_share,
  single_node_cell_grounding_share, small_cell_node_count,
  small_cell_node_share, small_cell_grounding_share, then
  node_share_<range> and grounding_share_<range> for each range of
  cell_descriptions.CELL_SIZE_RANGES.

Numbers have six decimals.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from defgraph.common.file_io import write_tsv
from defgraph.comparison.cell_descriptions import (
    CELL_SIZE_RANGES,
    CellSizes,
    ContributionGroup,
)
from defgraph.comparison.comparison_io import format_value

CELLS_DIR = "cells"
CONTRIBUTIONS_FILE = "contributions.tsv"
CELL_SIZES_FILE = "cell_sizes.tsv"
GROUP_HEADER = (
    "grouping",
    "group",
    "node_count",
    "grounding_share_sum",
    "contribution_sum",
    "contribution_over_grounding_share_sum",
    "mean_translation_share",
    "mean_cell_mean_translation_share",
    "zero_translation_share_count",
    "node_share",
    "mean_grounding_share",
    "mean_excess_translation_share",
)
CONTRIBUTIONS_HEADER = ("direction", "analysis", "band_count", *GROUP_HEADER)


def format_group(
    group: ContributionGroup, node_total: int, grounding_share_total: float
) -> list[str]:
    """Format one group of contributions as the columns of GROUP_HEADER.

    Parameters
    ----------
    group
        The sums of one group of kept source nodes.
    node_total
        The number of all kept nodes.
    grounding_share_total
        The sum of the grounding shares of all kept nodes.

    Returns
    -------
    list[str]
        The values of GROUP_HEADER, as text with six decimals.
    """
    mean_translation_share = group.translation_share_sum / group.node_count
    mean_cell_mean = group.cell_mean_sum / group.node_count
    return [
        group.grouping,
        group.group,
        str(group.node_count),
        format_value(group.grounding_share_sum),
        format_value(group.contribution_sum),
        format_value(group.contribution_sum / grounding_share_total),
        format_value(mean_translation_share),
        format_value(mean_cell_mean),
        str(group.zero_translation_share_count),
        format_value(group.node_count / node_total),
        format_value(group.grounding_share_sum / group.node_count),
        format_value(mean_translation_share - mean_cell_mean),
    ]


def make_cell_sizes_header() -> tuple[str, ...]:
    """Return the header of cell_sizes.tsv.

    Returns
    -------
    tuple[str, ...]
        The fixed columns, then a node share and a grounding share column
        for each range of CELL_SIZE_RANGES.
    """
    header = [
        "direction",
        "analysis",
        "band_count",
        "node_count",
        "cell_count",
        "median_cell_size",
        "median_node_cell_size",
        "largest_cell_size",
        "single_node_cell_node_count",
        "single_node_cell_node_share",
        "single_node_cell_grounding_share",
        "small_cell_node_count",
        "small_cell_node_share",
        "small_cell_grounding_share",
    ]
    for name, _, _ in CELL_SIZE_RANGES:
        header.append(f"node_share_{name}")
    for name, _, _ in CELL_SIZE_RANGES:
        header.append(f"grounding_share_{name}")
    return tuple(header)


CELL_SIZES_HEADER = make_cell_sizes_header()


@dataclass(frozen=True, slots=True)
class CellsRow:
    """The contributions and the cell sizes of one direction and analysis.

    grounding_share_total is the sum of the grounding shares of all kept
    nodes.
    """

    direction: str
    analysis: str
    band_count: int
    grounding_share_total: float
    groups: list[ContributionGroup]
    sizes: CellSizes


def write_cells(out_dir: Path, rows: Iterable[CellsRow]) -> None:
    """Write contributions.tsv and cell_sizes.tsv.

    Parameters
    ----------
    out_dir
        The cells folder of a comparison and grounding share; it is made
        if missing.
    rows
        One row per direction and analysis, in the order to write them.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    write_tsv(
        out_dir / CONTRIBUTIONS_FILE,
        CONTRIBUTIONS_HEADER,
        _make_contribution_rows(row_list),
    )
    write_tsv(out_dir / CELL_SIZES_FILE, CELL_SIZES_HEADER, _make_size_rows(row_list))


def _make_contribution_rows(rows: Iterable[CellsRow]) -> Iterator[list[str]]:
    """Format each group of each row of contributions.tsv."""
    for row in rows:
        for group in row.groups:
            yield [
                row.direction,
                row.analysis,
                str(row.band_count),
                *format_group(group, row.sizes.node_count, row.grounding_share_total),
            ]


def _make_size_rows(rows: Iterable[CellsRow]) -> Iterator[list[str]]:
    """Format each row of cell_sizes.tsv."""
    for row in rows:
        sizes = row.sizes
        values = [
            row.direction,
            row.analysis,
            str(row.band_count),
            str(sizes.node_count),
            str(sizes.cell_count),
            format_value(sizes.median_cell_size),
            format_value(sizes.median_node_cell_size),
            str(sizes.largest_cell_size),
            str(sizes.single_node_cell_node_count),
            format_value(sizes.single_node_cell_node_count / sizes.node_count),
            format_value(sizes.single_node_cell_grounding_share),
            str(sizes.small_cell_node_count),
            format_value(sizes.small_cell_node_count / sizes.node_count),
            format_value(sizes.small_cell_grounding_share),
        ]
        for share in sizes.range_node_shares:
            values.append(format_value(share))
        for share in sizes.range_grounding_shares:
            values.append(format_value(share))
        yield values
