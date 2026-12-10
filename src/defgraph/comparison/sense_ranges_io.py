"""Write the check of how the range of senses moves the comparisons.

scripts/comparison/05_check_sense_range.py writes into
<results dir>/comparison/sense_range_check/<share>/:

- sense_range_check.tsv: one row per analysis (in the order of
  directions.list_analyses) and set of source nodes (all: those both rules
  keep; then only_shared_senses: those of them all of whose senses lie in
  shared synsets), for the direction from pwn/all/L1 to pwn/shared/L1.
  Columns: analysis, band_count, source_nodes;
  synset_source_node_count, synset_cell_count, synset_preservation_index,
  synset_monte_carlo_error (by synsets, sense_range_synsets);
  headword_source_node_count, headword_cell_count,
  headword_preservation_index, headword_monte_carlo_error (by the same
  headword, sense_range), over the same nodes. Then
  target_self_preservation_index and
  target_self_monte_carlo_error (the self comparison of pwn/shared/L1
  over all its nodes); divided_by_target_self and headword_minus_divided;
  same_nodes_self_preservation_index and same_nodes_self_monte_carlo_error
  (on the only_shared_senses rows the self comparison over the same
  source nodes; on the all rows the self comparison over all nodes, the
  same as target_self); divided_by_same_nodes_self and
  headword_minus_divided_by_same_nodes_self. Last,
  source_self_preservation_index and source_self_monte_carlo_error (the
  self comparison of pwn/all/L1, the source graph, over all its nodes);
  divided_by_source_self and headword_minus_divided_by_source_self.
- outside_senses.tsv: quantity and value, one row per field of
  sense_ranges.OutsideSenseCounts, in its order.

Numbers have six decimals; a measure that is not defined is written "undefined".
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from defgraph.common.file_io import write_tsv
from defgraph.comparison.comparison_io import format_value
from defgraph.comparison.differences import normalize_index
from defgraph.comparison.sense_ranges import (
    OutsideSenseCounts,
    RestrictedMeasures,
)

SENSE_RANGE_CHECK_DIR = "sense_range_check"
SENSE_RANGE_CHECK_HEADER = (
    "analysis",
    "band_count",
    "source_nodes",
    "synset_source_node_count",
    "synset_cell_count",
    "synset_preservation_index",
    "synset_monte_carlo_error",
    "headword_source_node_count",
    "headword_cell_count",
    "headword_preservation_index",
    "headword_monte_carlo_error",
    "target_self_preservation_index",
    "target_self_monte_carlo_error",
    "divided_by_target_self",
    "headword_minus_divided",
    "same_nodes_self_preservation_index",
    "same_nodes_self_monte_carlo_error",
    "divided_by_same_nodes_self",
    "headword_minus_divided_by_same_nodes_self",
    "source_self_preservation_index",
    "source_self_monte_carlo_error",
    "divided_by_source_self",
    "headword_minus_divided_by_source_self",
)
OUTSIDE_SENSES_HEADER = ("quantity", "value")


@dataclass(frozen=True, slots=True)
class SenseRangeRow:
    """One analysis of the sense range check over one set of source nodes.

    synset and headword are the direction from pwn/all/L1 by each rule;
    target_self is the self comparison of pwn/shared/L1 over all its
    nodes; same_nodes_self is the one over the same source nodes on the
    only_shared_senses rows, and target_self again on the all rows;
    source_self is the self comparison of pwn/all/L1 over all its nodes.
    """

    analysis: str
    band_count: int
    source_nodes: str
    synset: RestrictedMeasures
    headword: RestrictedMeasures
    target_self: RestrictedMeasures
    same_nodes_self: RestrictedMeasures
    source_self: RestrictedMeasures


def subtract_values(first: float | None, second: float | None) -> float | None:
    """Return first - second, or None when either is not defined.

    Parameters
    ----------
    first
        The first value.
    second
        The value subtracted.

    Returns
    -------
    float | None
        The difference.
    """
    if first is None or second is None:
        return None
    return first - second


def write_sense_range_check(
    out_dir: Path, rows: Iterable[SenseRangeRow], counts: OutsideSenseCounts
) -> None:
    """Write sense_range_check.tsv and outside_senses.tsv.

    Parameters
    ----------
    out_dir
        The folder of the grounding share; it is made if missing.
    rows
        The rows of sense_range_check.tsv, in the order to write them.
    counts
        The counts of outside_senses.tsv.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(
        out_dir / "sense_range_check.tsv",
        SENSE_RANGE_CHECK_HEADER,
        _make_sense_range_rows(rows),
    )
    outside_rows = [
        ["cycle_node_count", str(counts.cycle_node_count)],
        ["outside_node_count", str(counts.outside_node_count)],
        ["only_outside_node_count", str(counts.only_outside_node_count)],
        ["kept_node_count", str(counts.kept_node_count)],
        ["kept_own_headword_count", str(counts.kept_own_headword_count)],
        ["kept_outside_node_count", str(counts.kept_outside_node_count)],
        [
            "kept_outside_grounding_share",
            format_value(counts.kept_outside_grounding_share),
        ],
        ["outside_grounding_share", format_value(counts.outside_grounding_share)],
    ]
    write_tsv(out_dir / "outside_senses.tsv", OUTSIDE_SENSES_HEADER, outside_rows)


def _make_sense_range_rows(rows: Iterable[SenseRangeRow]) -> Iterator[list[str]]:
    """Format each row of sense_range_check.tsv."""
    for row in rows:
        synset_index = row.synset.measures.preservation_index
        headword_index = row.headword.measures.preservation_index
        target_self = row.target_self.measures.preservation_index
        same_self = row.same_nodes_self.measures.preservation_index
        source_self = row.source_self.measures.preservation_index
        divided = normalize_index(synset_index, target_self)
        divided_same = normalize_index(synset_index, same_self)
        divided_source = normalize_index(synset_index, source_self)
        yield [
            row.analysis,
            str(row.band_count),
            row.source_nodes,
            str(row.synset.source_node_count),
            str(row.synset.cell_count),
            format_value(synset_index),
            format_value(row.synset.monte_carlo_error),
            str(row.headword.source_node_count),
            str(row.headword.cell_count),
            format_value(headword_index),
            format_value(row.headword.monte_carlo_error),
            format_value(target_self),
            format_value(row.target_self.monte_carlo_error),
            format_value(divided),
            format_value(subtract_values(headword_index, divided)),
            format_value(same_self),
            format_value(row.same_nodes_self.monte_carlo_error),
            format_value(divided_same),
            format_value(subtract_values(headword_index, divided_same)),
            format_value(source_self),
            format_value(row.source_self.monte_carlo_error),
            format_value(divided_source),
            format_value(subtract_values(headword_index, divided_source)),
        ]
