"""Write the source swaps.

scripts/comparison/07_measure_source_swap.py writes into
<results dir>/comparison/source_swap/<share>/:

- source_swap.tsv: one row per target graph (jwn, then pwn), analysis
  (source_swap.SWAP_ANALYSES, in that order) and cell rule
  (source_swap.SWAP_CELL_RULES, in that order). Columns: target, analysis,
  band_count, cell_rule, common_source_node_count, cell_count, the
  preservation index and the p-value with PWN's grounding shares and with
  Wiktionary's (pwn_preservation_index, wkt_preservation_index,
  pwn_p_value, wkt_p_value), the difference (PWN's index minus
  Wiktionary's) and the reproduced share, each with the 2.5th and 97.5th
  percentiles over resamples of the common source nodes. Then
  target_self_preservation_index, the index of the target graph's self
  comparison with the same analysis and bands; both indexes divided by it
  (pwn_normalized_preservation_index, wkt_normalized_preservation_index);
  and normalized_difference, PWN's normalized index minus Wiktionary's,
  with normalized_difference_low and normalized_difference_high from the
  same resamples, each resampled difference divided by the same index.

Numbers have six decimals; a measure that is not defined is written
"undefined".
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from defgraph.common.file_io import write_tsv
from defgraph.comparison.comparison_io import STAGE, format_value
from defgraph.comparison.source_swap import SwapRow

SOURCE_SWAP_DIR = "source_swap"
SOURCE_SWAP_FILE = "source_swap.tsv"
SOURCE_SWAP_HEADER = (
    "target",
    "analysis",
    "band_count",
    "cell_rule",
    "common_source_node_count",
    "cell_count",
    "pwn_preservation_index",
    "wkt_preservation_index",
    "pwn_p_value",
    "wkt_p_value",
    "difference",
    "difference_low",
    "difference_high",
    "reproduced_share",
    "reproduced_share_low",
    "reproduced_share_high",
    "target_self_preservation_index",
    "pwn_normalized_preservation_index",
    "wkt_normalized_preservation_index",
    "normalized_difference",
    "normalized_difference_low",
    "normalized_difference_high",
)


def get_source_swap_dir(results_dir: Path, share_name: str) -> Path:
    """Return the folder of the source swaps of one grounding share.

    Parameters
    ----------
    results_dir
        The folder that holds the results of every stage.
    share_name
        penalty_8, penalty_16 or random_order.

    Returns
    -------
    Path
        <results dir>/comparison/source_swap/<share>.
    """
    return results_dir / STAGE / SOURCE_SWAP_DIR / share_name


def write_source_swap(out_dir: Path, rows: Iterable[SwapRow]) -> Path:
    """Write source_swap.tsv.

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
    path = out_dir / SOURCE_SWAP_FILE
    write_tsv(path, SOURCE_SWAP_HEADER, _make_rows(rows))
    return path


def _make_rows(rows: Iterable[SwapRow]) -> Iterator[list[str]]:
    """Format each row of source_swap.tsv."""
    for row in rows:
        measures = row.measures
        yield [
            row.target,
            row.analysis,
            str(row.band_count),
            row.cell_rule,
            str(measures.common_source_node_count),
            str(measures.cell_count),
            format_value(measures.preservation_indexes[0]),
            format_value(measures.preservation_indexes[1]),
            format_value(measures.p_values[0]),
            format_value(measures.p_values[1]),
            format_value(measures.difference),
            *_format_interval(measures.difference_interval),
            format_value(measures.reproduced_share),
            *_format_interval(measures.reproduced_share_interval),
            format_value(measures.self_index),
            format_value(measures.normalized_indexes[0]),
            format_value(measures.normalized_indexes[1]),
            format_value(measures.normalized_difference),
            *_format_interval(measures.normalized_difference_interval),
        ]


def _format_interval(interval: tuple[float, float] | None) -> list[str]:
    """Write an interval's two ends, or "undefined" twice."""
    if interval is None:
        return [format_value(None), format_value(None)]
    return [format_value(interval[0]), format_value(interval[1])]
