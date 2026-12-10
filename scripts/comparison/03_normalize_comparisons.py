"""Divide each comparison's preservation index by its target's self comparison.

See docs/comparison.md §4. For one grounding share, reads the
analyses.tsv of each comparison given (scripts/comparison/01_compare_languages.py), the
cell_rules/analyses.tsv of each comparison named by --cell-rules, and the
self_comparison.tsv of every graph they need
(scripts/comparison/02_compare_with_itself.py). A comparison named by
--cell-rules must have its cell rules, one not
named must have none, and every name must be among the comparisons
given, so that no analysis is left out unseen.
Each index is divided by the index of the target graph's self comparison
with the same analysis and bands, by the rule of
differences.find_self_rule (1 by the same headword), and, as a check of
the normalization, by the source graph's. Writes
<results dir>/comparison/normalized/<share>/normalized.tsv (columns in
src/defgraph/comparison/normalization_io.py) and the run record.

Example (one line):
    uv run python scripts/comparison/03_normalize_comparisons.py --share penalty_16
    --comparisons main_comparison --cell-rules
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from defgraph.common.file_io import compute_sha256
from defgraph.common.run_record import now, start_logging, write_run_record
from defgraph.comparison.comparison_io import ANALYSES_FILE, CELL_RULES_DIR, STAGE
from defgraph.comparison.differences import NormalizedRow, find_self_rule
from defgraph.comparison.directions import (
    COMPARISON_GRAPHS,
    TRANSLATION_KINDS,
    find_direction_graphs,
)
from defgraph.comparison.normalization_io import (
    NORMALIZED_DIR,
    AnalysisIndex,
    get_output_dir,
    read_analysis_indexes,
    write_normalized,
)
from defgraph.comparison.self_comparison_io import (
    SELF_COMPARISON_FILE,
    get_self_comparison_dir,
    read_self_indexes,
)
from defgraph.graph.types import GraphId

SHARE_NAMES = ("penalty_8", "penalty_16", "random_order")
# The divisor by the same headword, whose self comparison gives 1.
SAME_HEADWORD_DIVISOR = 1.0


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--share", required=True, choices=SHARE_NAMES, help="which grounding share"
    )
    parser.add_argument(
        "--comparisons",
        nargs="+",
        choices=sorted(COMPARISON_GRAPHS),
        default=list(COMPARISON_GRAPHS),
        help="the comparisons to normalize, in this order (default: all)",
    )
    parser.add_argument(
        "--cell-rules",
        nargs="*",
        choices=sorted(COMPARISON_GRAPHS),
        required=True,
        help="the comparisons whose cell rules are normalized too; none when"
        " given without a name",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("data/results"),
        help="the folder that holds the results of every stage (default: data/results)",
    )
    args = parser.parse_args()
    # A name that is not normalized would leave its cell rules out unseen.
    not_normalized = sorted(set(args.cell_rules) - set(args.comparisons))
    if not_normalized:
        parser.error(f"--cell-rules names comparisons not normalized: {not_normalized}")
    return args


def main() -> None:
    """Read every comparison and the self comparisons, divide, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    input_sha256: dict[str, str] = {}
    self_indexes: dict[GraphId, dict[tuple[str, str, int], float | None]] = {}
    rows = []
    for comparison in args.comparisons:
        for analysis_row in read_comparison(args, comparison, input_sha256):
            graphs = find_direction_graphs(comparison, analysis_row.direction)
            divisors = []
            for graph_id in (graphs[1], graphs[0]):
                divisors.append(
                    find_divisor(
                        args, (comparison, analysis_row), graph_id, self_indexes
                    )
                )
            rows.append(
                NormalizedRow(
                    comparison=comparison,
                    direction=analysis_row.direction,
                    analysis=analysis_row.analysis,
                    band_count=analysis_row.band_count,
                    source_node_count=analysis_row.source_node_count,
                    preservation_index=analysis_row.preservation_index,
                    target_self_index=divisors[0],
                    source_self_index=divisors[1],
                )
            )
        logging.info(f"normalized\t{comparison}")
    for graph_id in self_indexes:
        record_self_comparison(args, graph_id, input_sha256)
    out_dir = get_output_dir(args.results_dir, NORMALIZED_DIR, args.share)
    write_normalized(out_dir, rows)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def read_comparison(
    args: argparse.Namespace, comparison: str, input_sha256: dict[str, str]
) -> list[AnalysisIndex]:
    """Read a comparison's analyses, then its cell rules if --cell-rules names it.

    Raises ValueError if a named comparison has no cell rules, or if one
    that is not named has them.
    """
    share_dir = args.results_dir / STAGE / comparison / args.share
    paths = [share_dir / ANALYSES_FILE]
    cell_rules_path = share_dir / CELL_RULES_DIR / ANALYSES_FILE
    is_named = comparison in args.cell_rules
    if is_named and not cell_rules_path.exists():
        message = f"{comparison} is named by --cell-rules but has no {cell_rules_path}"
        raise ValueError(message)
    if not is_named and cell_rules_path.exists():
        message = f"{comparison} has {cell_rules_path}; name it by --cell-rules"
        raise ValueError(message)
    if is_named:
        paths.append(cell_rules_path)
    analysis_rows = []
    for path in paths:
        analysis_rows += read_analysis_indexes(path)
        relative = path.relative_to(args.results_dir).as_posix()
        input_sha256[relative] = compute_sha256(path)
    logging.info(f"files_read\t{comparison}\t{len(paths)}")
    return analysis_rows


def find_divisor(
    args: argparse.Namespace,
    analysis_of: tuple[str, AnalysisIndex],
    graph_id: GraphId,
    self_indexes: dict[GraphId, dict[tuple[str, str, int], float | None]],
) -> float | None:
    """Return the index of a graph's self comparison that divides one analysis.

    analysis_of holds the comparison's name and the analysis; the self
    comparisons read are kept in self_indexes, by graph.
    """
    comparison, analysis_row = analysis_of
    rule = find_self_rule(TRANSLATION_KINDS[comparison], graph_id)
    if rule is None:
        return SAME_HEADWORD_DIVISOR
    if graph_id not in self_indexes:
        self_indexes[graph_id] = read_self_indexes(
            args.results_dir, graph_id, args.share
        )
    key = (rule, analysis_row.analysis, analysis_row.band_count)
    if key not in self_indexes[graph_id]:
        message = f"the self comparison of {graph_id} has no {key}"
        raise ValueError(message)
    return self_indexes[graph_id][key]


def record_self_comparison(
    args: argparse.Namespace, graph_id: GraphId, input_sha256: dict[str, str]
) -> None:
    """Add the hash of one graph's self_comparison.tsv to the run's inputs."""
    folder = get_self_comparison_dir(args.results_dir, graph_id, args.share)
    path = folder / SELF_COMPARISON_FILE
    input_sha256[path.relative_to(args.results_dir).as_posix()] = compute_sha256(path)


if __name__ == "__main__":
    main()
