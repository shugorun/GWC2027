"""Compare the grounding shares of two graphs (docs/comparison.md §1, §2).

Reads both graphs of a comparison (main_comparison: pwn/shared/L1 and
jwn/all/L1; the English comparisons whose translation is the same
headword: wiktionary_shared and sense_range; sense_range_synsets
with translations that share a synset; wiktionary_jwn: wkt/pwn_shared/L1
and jwn/all/L1, whose Wiktionary nodes take the synsets of the same
headword in pwn/shared/L1, read for its senses only; and
wiktionary_shared_synsets, the graphs of wiktionary_shared with the
translations of wiktionary_jwn) and their grounding results for one
grounding share, as written by scripts/grounding/01_estimate_grounding_shares.py, using
the last attempt of each. For both directions it runs the analyses of
directions.list_analyses, or with --analyses cell_rules those of
directions.CELL_RULE_ANALYSES, each with its own shuffles and resamples,
whose seeds are derived from the main seed and the analysis. Writes
<results dir>/comparison/<comparison>/<share>/analyses.tsv, or
<share>/cell_rules/analyses.tsv for the cell rules (one row per direction
and analysis; columns in comparison_io.ANALYSES_HEADER), and the run
record.

Example, with the main seed of the paper's runs (one line):
    uv run python scripts/comparison/01_compare_languages.py
    --comparison main_comparison --share penalty_8 --seed 326616542
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from defgraph.common.options import read_count
from defgraph.common.run_record import now, start_logging, write_run_record
from defgraph.comparison.analysis import MIN_RESAMPLE_COUNT
from defgraph.comparison.comparison_io import CELL_RULES_DIR, STAGE, write_analyses
from defgraph.comparison.directions import (
    CELL_RULE_ANALYSES,
    COMPARISON_GRAPHS,
    DIRECTION_NAMES,
    PWN_SENSE_GRAPHS,
    TRANSLATION_KINDS,
    AnalysisRow,
    Language,
    RunCounts,
    list_analyses,
    make_direction,
    run_analysis,
)
from defgraph.comparison.language_io import read_language, read_pwn_senses
from defgraph.graph.types import GraphId, Sense, format_graph_path
from defgraph.grounding.seeds import derive_seed

SHARE_NAMES = ("penalty_8", "penalty_16", "random_order")
# The analyses of directions.list_analyses, or the cell rules.
ANALYSIS_SETS = ("main", "cell_rules")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--comparison",
        required=True,
        choices=sorted(COMPARISON_GRAPHS),
        help="which pair of graphs to compare",
    )
    parser.add_argument(
        "--share", required=True, choices=SHARE_NAMES, help="which grounding share"
    )
    parser.add_argument(
        "--analyses",
        choices=ANALYSIS_SETS,
        default="main",
        help="the comparison's own analyses (main, the default) or the cell rules",
    )
    parser.add_argument("--seed", type=int, required=True, help="the main seed")
    parser.add_argument(
        "--shuffle-count", type=read_count, default=10000, help="default: 10000"
    )
    parser.add_argument(
        "--resample-count",
        type=read_count,
        default=1000,
        help="at least 2 (default: 1000)",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="the folder that holds every graph (default: data/processed)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("data/results"),
        help="the folder that holds the results of every stage (default: data/results)",
    )
    args = parser.parse_args()
    # A standard deviation needs two resamples; refuse fewer before any work.
    if args.resample_count < MIN_RESAMPLE_COUNT:
        parser.error(f"--resample-count must be at least {MIN_RESAMPLE_COUNT}")
    return args


def main() -> None:
    """Read both languages, run every analysis in both directions, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    first_id, second_id = COMPARISON_GRAPHS[args.comparison]
    input_sha256: dict[str, str] = {}
    languages = (
        read_and_log_language(args, first_id, input_sha256),
        read_and_log_language(args, second_id, input_sha256),
    )
    pwn_senses = read_pwn_senses_if_needed(args, input_sha256)
    direction_names = DIRECTION_NAMES[args.comparison]
    counts = RunCounts(args.shuffle_count, args.resample_count)
    rows = []
    for direction_name, source, target in (
        (direction_names[0], languages[0], languages[1]),
        (direction_names[1], languages[1], languages[0]),
    ):
        direction = make_direction(
            direction_name,
            source,
            target,
            TRANSLATION_KINDS[args.comparison],
            pwn_senses,
        )
        for analysis in choose_analyses(args):
            role = (args.comparison, direction_name, args.share, *analysis)
            generators = (
                random.Random(derive_seed(args.seed, (*role, "shuffles"))),
                random.Random(derive_seed(args.seed, (*role, "resampling"))),
            )
            row = run_analysis(direction, analysis, counts, generators)
            log_row(row)
            rows.append(row)
    out_dir = args.results_dir / STAGE / args.comparison / args.share
    if args.analyses == "cell_rules":
        out_dir = out_dir / CELL_RULES_DIR
    write_analyses(out_dir, rows)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def choose_analyses(args: argparse.Namespace) -> list[tuple[str, int]]:
    """Return the analyses to run: the comparison's own, or the cell rules."""
    if args.analyses == "cell_rules":
        return list(CELL_RULE_ANALYSES)
    return list_analyses(args.comparison, args.share)


def read_pwn_senses_if_needed(
    args: argparse.Namespace, input_sha256: dict[str, str]
) -> tuple[Sense, ...]:
    """Read the PWN senses that Wiktionary nodes take, if the comparison needs them."""
    if args.comparison not in PWN_SENSE_GRAPHS:
        return ()
    pwn_id = PWN_SENSE_GRAPHS[args.comparison]
    return read_pwn_senses(args.processed_dir, pwn_id, input_sha256)


def read_and_log_language(
    args: argparse.Namespace, graph_id: GraphId, input_sha256: dict[str, str]
) -> Language:
    """Read one graph and its grounding results, and log the attempt used."""
    folders = (args.processed_dir, args.results_dir)
    language, attempt, flag_count = read_language(
        folders, graph_id, args.share, input_sha256
    )
    # The attempt used and its flagged checks are logged, so that the log
    # shows whether the grounding run passed its checks.
    # The graph's path, since both graphs of an English comparison can be PWN's.
    graph = format_graph_path(graph_id)
    logging.info(f"attempt_used\t{graph}\t{attempt}")
    logging.info(f"flagged_check_count\t{graph}\t{flag_count}")
    return language


def log_row(row: AnalysisRow) -> None:
    """Log one analysis: its name, its preservation index and its p-value."""
    index = row.measures.preservation_index
    index_text = "undefined" if index is None else f"{index:.6f}"
    logging.info(
        f"{row.direction}\t{row.analysis}\t{row.band_count}"
        f"\tpreservation_index\t{index_text}\tp_value\t{row.measures.p_value:.6f}"
    )


if __name__ == "__main__":
    main()
