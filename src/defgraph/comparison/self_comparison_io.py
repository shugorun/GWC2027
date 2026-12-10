"""Write and read the results of a graph's self comparison.

scripts/comparison/02_compare_with_itself.py writes, for one graph and grounding share,
into <results dir>/comparison/self_comparison/<graph>/<share>/:

- self_comparison.tsv: one row per rule of translation and analysis, in
  the order they run (self_comparison.list_self_translation_kinds, then
  SELF_ANALYSES). Columns: translation (synset, pwn_headword or
  same_headword), analysis, band_count, source_node_count, cell_count,
  overlap, shuffle_mean, largest_overlap, preservation_index and
  preservation_index_monte_carlo_error.
- split_halves.tsv: in the same order, the preservation index from all
  runs (preservation_index), the one with grounding shares from the first
  half of the runs and translation shares from the second
  (split_preservation_index), and the second minus the first
  (difference). Columns: translation, analysis, band_count,
  preservation_index, split_preservation_index, difference.

Numbers have six decimals; a measure that is not defined is written
"undefined".
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from defgraph.common.file_io import read_tsv, write_tsv
from defgraph.comparison.comparison_io import STAGE, format_value
from defgraph.comparison.self_comparison import SelfComparisonRow, SplitHalvesRow
from defgraph.graph.types import GraphId, format_graph_path

SELF_COMPARISON_DIR = "self_comparison"
SELF_COMPARISON_FILE = "self_comparison.tsv"
SPLIT_HALVES_FILE = "split_halves.tsv"
SELF_COMPARISON_HEADER = (
    "translation",
    "analysis",
    "band_count",
    "source_node_count",
    "cell_count",
    "overlap",
    "shuffle_mean",
    "largest_overlap",
    "preservation_index",
    "preservation_index_monte_carlo_error",
)
SPLIT_HALVES_HEADER = (
    "translation",
    "analysis",
    "band_count",
    "preservation_index",
    "split_preservation_index",
    "difference",
)


def get_self_comparison_dir(
    results_dir: Path, graph_id: GraphId, share_name: str
) -> Path:
    """Return the folder of one graph's self comparison at one grounding share.

    Parameters
    ----------
    results_dir
        The folder that holds the results of every stage.
    graph_id
        The graph.
    share_name
        penalty_<n> or random_order.

    Returns
    -------
    Path
        results_dir/comparison/self_comparison/<graph>/<share_name>.
    """
    graph_path = format_graph_path(graph_id)
    return results_dir / STAGE / SELF_COMPARISON_DIR / graph_path / share_name


def write_self_comparison(out_dir: Path, rows: Iterable[SelfComparisonRow]) -> Path:
    """Write self_comparison.tsv.

    Parameters
    ----------
    out_dir
        The folder of the graph and grounding share; it is made if missing.
    rows
        The analyses, in the order they ran.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SELF_COMPARISON_FILE
    write_tsv(path, SELF_COMPARISON_HEADER, _make_self_rows(rows))
    return path


def _make_self_rows(rows: Iterable[SelfComparisonRow]) -> Iterator[list[str]]:
    """Format each row of self_comparison.tsv."""
    for row in rows:
        yield [
            row.translation_kind,
            row.analysis,
            str(row.band_count),
            str(row.source_node_count),
            str(row.cell_count),
            format_value(row.measures.overlap),
            format_value(row.measures.shuffle_mean),
            format_value(row.measures.largest_overlap),
            format_value(row.measures.preservation_index),
            format_value(row.monte_carlo_error),
        ]


def write_split_halves(out_dir: Path, rows: Iterable[SplitHalvesRow]) -> Path:
    """Write split_halves.tsv.

    Parameters
    ----------
    out_dir
        The folder of the graph and grounding share; it is made if missing.
    rows
        The analyses, in the order they ran.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SPLIT_HALVES_FILE
    write_tsv(path, SPLIT_HALVES_HEADER, _make_split_rows(rows))
    return path


def _make_split_rows(rows: Iterable[SplitHalvesRow]) -> Iterator[list[str]]:
    """Format each row of split_halves.tsv."""
    for row in rows:
        difference = None
        if row.preservation_index is not None and row.split_index is not None:
            difference = row.split_index - row.preservation_index
        yield [
            row.translation_kind,
            row.analysis,
            str(row.band_count),
            format_value(row.preservation_index),
            format_value(row.split_index),
            format_value(difference),
        ]


def read_self_indexes(
    results_dir: Path, graph_id: GraphId, share_name: str
) -> dict[tuple[str, str, int], float | None]:
    """Read the preservation index of every analysis of one self comparison.

    Parameters
    ----------
    results_dir
        The folder that holds the results of every stage.
    graph_id
        The graph.
    share_name
        penalty_<n> or random_order.

    Returns
    -------
    dict[tuple[str, str, int], float | None]
        (translation, analysis, number of bands) -> the index as written,
        None where it is "undefined".
    """
    folder = get_self_comparison_dir(results_dir, graph_id, share_name)
    indexes: dict[tuple[str, str, int], float | None] = {}
    for values in read_tsv(folder / SELF_COMPARISON_FILE, SELF_COMPARISON_HEADER):
        index_text = values[8]
        index = None if index_text == "undefined" else float(index_text)
        indexes[(values[0], values[1], int(values[2]))] = index
    return indexes
