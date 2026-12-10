"""Read the indexes of the comparisons, and write them normalized and compared.

scripts/comparison/03_normalize_comparisons.py writes
<results dir>/comparison/normalized/<share>/normalized.tsv, one row per
comparison, direction and analysis: the comparisons in the order given,
and within each the rows of its analyses.tsv, then of its
cell_rules/analyses.tsv. Columns: comparison, direction, analysis,
band_count, source_node_count, preservation_index;
target_self_preservation_index, the index of the target graph's self
comparison with the same analysis and bands (1 by the same headword);
normalized_preservation_index, the first divided by the second;
source_self_preservation_index and divided_by_source_self, the same with
the source graph's self comparison, used only to check the normalization.

scripts/comparison/04_compare_differences.py writes
<results dir>/comparison/differences/<share>/differences.tsv, one row per
pair of comparisons (differences.DIFFERENCE_PAIRS, in that order) and
analysis (differences.DIFFERENCE_ANALYSES, in that order: those of the
self comparison, then source_core). Columns: pair,
analysis, band_count, common_source_node_count; for the first comparison
and the second: first_comparison, first_direction,
first_preservation_index (over the common source nodes),
first_self_preservation_index, first_normalized_preservation_index, and
the same for second_; normalized_difference with its difference interval
normalized_difference_low and normalized_difference_high; difference,
difference_low and difference_high, the same before division.

scripts/comparison/04_compare_differences.py and
scripts/comparison/06_check_english_nodes.py write p_values.tsv beside
their differences.tsv, one row per pair, analysis and
direction (the first of the pair, then the second), in the order of
their differences.tsv.
Columns: pair, analysis, band_count, comparison, direction,
source_node_count (the common source nodes of the pair that the direction
keeps) and p_value (over those nodes, with the bands and cells made among
them).

scripts/comparison/04_compare_differences.py also writes contributions.tsv beside its
differences.tsv: the contributions of each direction over the common
source nodes of its pair, by group (cell_descriptions.group_contributions,
whose groups it keeps in their order). One row per pair, analysis,
direction (the first of the pair, then the second) and group, in the
order of differences.tsv. Columns: pair, analysis, band_count,
comparison, direction, then those of cell_descriptions_io.GROUP_HEADER,
with node_share and contribution_over_grounding_share_sum taken over the
pair's nodes that the direction keeps.

Numbers have six decimals; a measure that is not defined is written
"undefined".
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from defgraph.common.file_io import read_tsv, write_tsv
from defgraph.comparison.cell_descriptions_io import GROUP_HEADER, format_group
from defgraph.comparison.comparison_io import ANALYSES_HEADER, STAGE, format_value
from defgraph.comparison.differences import (
    ContributionsRow,
    DifferenceRow,
    NormalizedRow,
    PValueRow,
    normalize_index,
)

NORMALIZED_DIR = "normalized"
NORMALIZED_FILE = "normalized.tsv"
DIFFERENCES_DIR = "differences"
DIFFERENCES_FILE = "differences.tsv"
P_VALUES_FILE = "p_values.tsv"
PAIR_CONTRIBUTIONS_FILE = "contributions.tsv"
PAIR_CONTRIBUTIONS_HEADER = (
    "pair",
    "analysis",
    "band_count",
    "comparison",
    "direction",
    *GROUP_HEADER,
)
P_VALUES_HEADER = (
    "pair",
    "analysis",
    "band_count",
    "comparison",
    "direction",
    "source_node_count",
    "p_value",
)
NORMALIZED_HEADER = (
    "comparison",
    "direction",
    "analysis",
    "band_count",
    "source_node_count",
    "preservation_index",
    "target_self_preservation_index",
    "normalized_preservation_index",
    "source_self_preservation_index",
    "divided_by_source_self",
)
DIFFERENCES_HEADER = (
    "pair",
    "analysis",
    "band_count",
    "common_source_node_count",
    "first_comparison",
    "first_direction",
    "first_preservation_index",
    "first_self_preservation_index",
    "first_normalized_preservation_index",
    "second_comparison",
    "second_direction",
    "second_preservation_index",
    "second_self_preservation_index",
    "second_normalized_preservation_index",
    "normalized_difference",
    "normalized_difference_low",
    "normalized_difference_high",
    "difference",
    "difference_low",
    "difference_high",
)


@dataclass(frozen=True, slots=True)
class AnalysisIndex:
    """One row of a comparison's analyses.tsv, as far as normalizing needs it.

    preservation_index is None where the file says "undefined".
    """

    direction: str
    analysis: str
    band_count: int
    source_node_count: int
    preservation_index: float | None


def read_analysis_indexes(path: Path) -> list[AnalysisIndex]:
    """Read the index of every analysis of one analyses.tsv.

    Parameters
    ----------
    path
        An analyses.tsv of scripts/comparison/01_compare_languages.py.

    Returns
    -------
    list[AnalysisIndex]
        Its rows, in the order of the file.
    """
    rows = []
    direction_column = ANALYSES_HEADER.index("direction")
    index_column = ANALYSES_HEADER.index("preservation_index")
    for values in read_tsv(path, ANALYSES_HEADER):
        index_text = values[index_column]
        rows.append(
            AnalysisIndex(
                direction=values[direction_column],
                analysis=values[direction_column + 1],
                band_count=int(values[direction_column + 2]),
                source_node_count=int(
                    values[ANALYSES_HEADER.index("source_node_count")]
                ),
                preservation_index=None
                if index_text == "undefined"
                else float(index_text),
            )
        )
    return rows


def get_output_dir(results_dir: Path, folder: str, share_name: str) -> Path:
    """Return results_dir/comparison/<folder>/<share_name>.

    Parameters
    ----------
    results_dir
        The folder that holds the results of every stage.
    folder
        NORMALIZED_DIR or DIFFERENCES_DIR.
    share_name
        penalty_<n> or random_order.

    Returns
    -------
    Path
        The folder of these results for one grounding share.
    """
    return results_dir / STAGE / folder / share_name


def write_normalized(out_dir: Path, rows: Iterable[NormalizedRow]) -> Path:
    """Write normalized.tsv.

    Parameters
    ----------
    out_dir
        The folder of the grounding share; it is made if missing.
    rows
        The rows, in the order to write them.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / NORMALIZED_FILE
    write_tsv(path, NORMALIZED_HEADER, _make_normalized_rows(rows))
    return path


def _make_normalized_rows(rows: Iterable[NormalizedRow]) -> Iterator[list[str]]:
    """Format each row of normalized.tsv."""
    for row in rows:
        yield [
            row.comparison,
            row.direction,
            row.analysis,
            str(row.band_count),
            str(row.source_node_count),
            format_value(row.preservation_index),
            format_value(row.target_self_index),
            format_value(
                normalize_index(row.preservation_index, row.target_self_index)
            ),
            format_value(row.source_self_index),
            format_value(
                normalize_index(row.preservation_index, row.source_self_index)
            ),
        ]


def write_differences(out_dir: Path, rows: Iterable[DifferenceRow]) -> Path:
    """Write differences.tsv.

    Parameters
    ----------
    out_dir
        The folder of the grounding share; it is made if missing.
    rows
        The rows, in the order to write them.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / DIFFERENCES_FILE
    write_tsv(path, DIFFERENCES_HEADER, _make_difference_rows(rows))
    return path


def _make_difference_rows(rows: Iterable[DifferenceRow]) -> Iterator[list[str]]:
    """Format each row of differences.tsv."""
    for row in rows:
        measures = row.measures
        values = [
            row.pair,
            row.analysis,
            str(row.band_count),
            str(measures.common_source_node_count),
        ]
        for side in range(2):
            index = measures.preservation_indexes[side]
            self_index = measures.self_indexes[side]
            values += [
                row.comparisons[side][0],
                row.comparisons[side][1],
                format_value(index),
                format_value(self_index),
                format_value(normalize_index(index, self_index)),
            ]
        values += [format_value(measures.normalized_difference)]
        values += format_interval(measures.normalized_interval)
        values += [format_value(measures.difference)]
        values += format_interval(measures.interval)
        yield values


def write_p_values(out_dir: Path, rows: Iterable[PValueRow]) -> Path:
    """Write p_values.tsv.

    Parameters
    ----------
    out_dir
        The folder of the grounding share; it is made if missing.
    rows
        The rows, in the order to write them.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / P_VALUES_FILE
    write_tsv(path, P_VALUES_HEADER, _make_p_value_rows(rows))
    return path


def _make_p_value_rows(rows: Iterable[PValueRow]) -> Iterator[list[str]]:
    """Format each row of p_values.tsv."""
    for row in rows:
        yield [
            row.pair,
            row.analysis,
            str(row.band_count),
            row.comparison,
            row.direction,
            str(row.source_node_count),
            format_value(row.p_value),
        ]


def write_pair_contributions(out_dir: Path, rows: Iterable[ContributionsRow]) -> Path:
    """Write the contributions.tsv of the differences.

    Parameters
    ----------
    out_dir
        The folder of the grounding share; it is made if missing.
    rows
        One row per pair, analysis and direction, in the order to write
        them.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / PAIR_CONTRIBUTIONS_FILE
    write_tsv(path, PAIR_CONTRIBUTIONS_HEADER, _make_pair_contribution_rows(rows))
    return path


def _make_pair_contribution_rows(
    rows: Iterable[ContributionsRow],
) -> Iterator[list[str]]:
    """Format each group of each row of the differences' contributions.tsv."""
    for row in rows:
        for group in row.groups:
            yield [
                row.pair,
                row.analysis,
                str(row.band_count),
                row.comparison,
                row.direction,
                *format_group(group, row.node_count, row.grounding_share_total),
            ]


def format_interval(interval: tuple[float, float] | None) -> list[str]:
    """Write an interval's two ends, or "undefined" twice.

    Parameters
    ----------
    interval
        The low and the high end, or None when not defined.

    Returns
    -------
    list[str]
        The two texts written to the file.
    """
    if interval is None:
        return [format_value(None), format_value(None)]
    return [format_value(interval[0]), format_value(interval[1])]
