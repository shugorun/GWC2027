"""Write the validation's files, and read the grounding shares it compares.

Files go into <results dir>/validation/<graph>/, each written whole or not
at all (defgraph.common.file_io.write_tsv). Numbers have six decimals, and
a value that is not defined is written "undefined".

- subgraphs.tsv: one row per kept sampled subgraph, by size range in
  order and then number: its size range (such as 6-9 nodes), number,
  numbers of nodes and edges, number and size of its minimum grounding
  sets, then for each kind of grounding share (penalty_8, penalty_16,
  random_order) the correlation with the minimum-set share, the mean
  absolute difference and the size ratio (the mean size of the kind's
  grounding sets over the minimum size).
- nodes.tsv: one row per node of each kept subgraph, in the same order and
  then the subgraph's node order: size range, number, lemma, pos,
  out-degree inside the subgraph, whether it lies in a mutual pair (yes or
  no), its minimum-set share and its share of each kind.
- summary.tsv: by size range, kind and subset (all, several_minimum_sets):
  the numbers of subgraphs and of undefined correlations, the median and
  10th percentile of the correlations, the mean absolute difference and
  the mean size ratio.
- groups.tsv: by size range, kind, grouping and group: the number of nodes
  and their mean difference (share minus minimum-set share). The groupings
  are out_degree_in_subgraph (1, 2 or 3_or_more), part_of_speech and
  mutual_pair (yes or no).
- draws.tsv: for each draw (small, mid), what became of the subgraphs
  grown: count name, size range (all, or the range of a skip) and count.
  The counts without_path_back, outside_open_ranges, duplicates, the skips
  and kept add up to grown.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from defgraph.common.file_io import write_tsv
from defgraph.comparison.comparison_io import format_value
from defgraph.validation.measures import (
    GroupRow,
    NodeRecord,
    SubgraphRecord,
    SummaryRow,
)
from defgraph.validation.subgraph_runs import DrawCounts
from defgraph.validation.subgraph_shares import SHARE_KINDS

STAGE = "validation"
SUBGRAPHS_FILE = "subgraphs.tsv"
NODES_FILE = "nodes.tsv"
SUMMARY_FILE = "summary.tsv"
GROUPS_FILE = "groups.tsv"
DRAWS_FILE = "draws.tsv"


def _make_subgraphs_header() -> tuple[str, ...]:
    """Return the columns of subgraphs.tsv."""
    header = [
        "size_range",
        "number",
        "node_count",
        "edge_count",
        "minimum_set_count",
        "minimum_size",
    ]
    for kind in SHARE_KINDS:
        header.extend(
            [
                f"{kind}_correlation",
                f"{kind}_mean_absolute_difference",
                f"{kind}_size_ratio",
            ]
        )
    return tuple(header)


SUBGRAPHS_HEADER = _make_subgraphs_header()
NODES_HEADER = (
    "size_range",
    "number",
    "lemma",
    "pos",
    "out_degree_in_subgraph",
    "is_in_mutual_pair",
    "minimum_set_share",
    *SHARE_KINDS,
)
SUMMARY_HEADER = (
    "size_range",
    "kind",
    "subset",
    "subgraph_count",
    "undefined_correlation_count",
    "median_correlation",
    "tenth_percentile_correlation",
    "mean_absolute_difference",
    "mean_size_ratio",
)
GROUPS_HEADER = (
    "size_range",
    "kind",
    "grouping",
    "group",
    "node_count",
    "mean_difference",
)
DRAWS_HEADER = ("draw", "count_name", "size_range", "count")


def write_subgraphs(out_dir: Path, records: Iterable[SubgraphRecord]) -> Path:
    """Write subgraphs.tsv.

    Parameters
    ----------
    out_dir
        The folder of this graph's validation; it is made if it is missing.
    records
        The kept subgraphs, by size range in order and then number.

    Returns
    -------
    Path
        The file written.
    """
    rows = []
    for record in records:
        row = [
            record.size_range,
            str(record.number),
            str(record.node_count),
            str(record.edge_count),
            str(record.minimum_set_count),
            str(record.minimum_size),
        ]
        for kind in SHARE_KINDS:
            agreement = record.agreements[kind]
            row.append(format_value(agreement.correlation))
            row.append(format_value(agreement.mean_absolute_difference))
            row.append(format_value(agreement.size_ratio))
        rows.append(row)
    return _write(out_dir / SUBGRAPHS_FILE, SUBGRAPHS_HEADER, rows)


def write_nodes(out_dir: Path, records: Iterable[NodeRecord]) -> Path:
    """Write nodes.tsv.

    Parameters
    ----------
    out_dir
        The folder of this graph's validation.
    records
        Every node of every kept subgraph, in subgraph order and then the
        subgraph's node order.

    Returns
    -------
    Path
        The file written.
    """
    rows = []
    for record in records:
        row = [
            record.size_range,
            str(record.number),
            record.node.lemma,
            record.node.pos,
            str(record.out_degree_in_subgraph),
            "yes" if record.is_in_mutual_pair else "no",
            format_value(record.minimum_set_share),
        ]
        for kind in SHARE_KINDS:
            row.append(format_value(record.shares[kind]))
        rows.append(row)
    return _write(out_dir / NODES_FILE, NODES_HEADER, rows)


def write_summary(out_dir: Path, rows: Iterable[SummaryRow]) -> Path:
    """Write summary.tsv.

    Parameters
    ----------
    out_dir
        The folder of this graph's validation.
    rows
        The summaries, in the order of measures.summarize_subgraphs.

    Returns
    -------
    Path
        The file written.
    """
    lines = []
    for row in rows:
        summary = row.summary
        lines.append(
            [
                row.size_range,
                row.kind,
                row.subset,
                str(summary.subgraph_count),
                str(summary.undefined_correlation_count),
                format_value(summary.median_correlation),
                format_value(summary.tenth_percentile_correlation),
                format_value(summary.mean_absolute_difference),
                format_value(summary.mean_size_ratio),
            ]
        )
    return _write(out_dir / SUMMARY_FILE, SUMMARY_HEADER, lines)


def write_groups(out_dir: Path, rows: Iterable[GroupRow]) -> Path:
    """Write groups.tsv.

    Parameters
    ----------
    out_dir
        The folder of this graph's validation.
    rows
        The group means, in the order of measures.group_differences.

    Returns
    -------
    Path
        The file written.
    """
    lines = []
    for row in rows:
        lines.append(
            [
                row.size_range,
                row.kind,
                row.grouping,
                row.group,
                str(row.node_count),
                format_value(row.mean_difference),
            ]
        )
    return _write(out_dir / GROUPS_FILE, GROUPS_HEADER, lines)


def write_draws(out_dir: Path, counts: Sequence[tuple[str, DrawCounts]]) -> Path:
    """Write draws.tsv.

    Parameters
    ----------
    out_dir
        The folder of this graph's validation.
    counts
        (draw name, its counts), in drawing order.

    Returns
    -------
    Path
        The file written: for each draw, grown, without_path_back,
        outside_open_ranges, duplicates and kept, then its skips by size
        range and reason, sorted.
    """
    lines = []
    for draw, draw_counts in counts:
        named_counts = [
            ("grown", draw_counts.grown),
            ("without_path_back", draw_counts.without_path_back),
            ("outside_open_ranges", draw_counts.outside_open_ranges),
            ("duplicates", draw_counts.duplicates),
            ("kept", draw_counts.kept),
        ]
        for count_name, count in named_counts:
            lines.append([draw, count_name, "all", str(count)])
        for (size_range, reason), count in sorted(draw_counts.skipped.items()):
            lines.append([draw, f"skipped_{reason}", size_range, str(count)])
    return _write(out_dir / DRAWS_FILE, DRAWS_HEADER, lines)


def _write(path: Path, header: tuple[str, ...], rows: list[list[str]]) -> Path:
    """Make the folder and write one TSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_tsv(path, header, rows)
    return path
