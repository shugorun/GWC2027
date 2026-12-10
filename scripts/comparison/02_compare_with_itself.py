"""Compare a graph with itself, the divisor of the normalized preservation index.

See docs/comparison.md §3. Reads one graph and its grounding results for
one grounding share, as scripts/comparison/01_compare_languages.py reads a language
(the last attempt), and for a Wiktionary graph the senses of
pwn/shared/L1, whose synsets its nodes take. For each rule of
self_comparison.list_self_translation_kinds and each analysis of
self_comparison.SELF_ANALYSES it measures the self comparison and its
Monte Carlo error (one draw of batches for both sides), and the index
between the two halves of the runs. Every random generator gets a seed
derived from the main seed and its role. Writes self_comparison.tsv and
split_halves.tsv into <results dir>/comparison/self_comparison/<graph>/
<share>/ (columns in src/defgraph/comparison/self_comparison_io.py) and
the run record.

Example, with the main seed of the paper's runs (one line):
    uv run python scripts/comparison/02_compare_with_itself.py --graph jwn/all/L1
    --share penalty_8 --seed 326616542
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from defgraph.common.options import read_count
from defgraph.common.run_record import now, start_logging, write_run_record
from defgraph.comparison.directions import Language, make_direction
from defgraph.comparison.language_io import read_language, read_pwn_senses
from defgraph.comparison.self_comparison import (
    MIN_RESAMPLE_COUNT,
    PWN_SENSE_GRAPH,
    SELF_ANALYSES,
    SELF_DIRECTION,
    SelfComparisonRow,
    SplitHalvesRow,
    list_self_translation_kinds,
    make_self_direction,
    measure_self_comparison,
    measure_split_halves,
    split_language,
)
from defgraph.comparison.self_comparison_io import (
    get_self_comparison_dir,
    write_self_comparison,
    write_split_halves,
)
from defgraph.graph.types import Sense, format_graph_path, parse_graph_path
from defgraph.grounding.seeds import derive_seed

SHARE_NAMES = ("penalty_8", "penalty_16", "random_order")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--graph", required=True, help="the graph's path, such as jwn/all/L1"
    )
    parser.add_argument(
        "--share", required=True, choices=SHARE_NAMES, help="which grounding share"
    )
    parser.add_argument("--seed", type=int, required=True, help="the main seed")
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
    """Read the graph, compare it with itself by each rule, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    graph_id = parse_graph_path(args.graph)
    input_sha256: dict[str, str] = {}
    folders = (args.processed_dir, args.results_dir)
    language, attempt, _ = read_language(folders, graph_id, args.share, input_sha256)
    logging.info(f"attempt_used	{format_graph_path(graph_id)}	{attempt}")
    pwn_senses = read_pwn_senses_if_needed(args, input_sha256)
    halves = split_language(language, find_size_penalty(args.share))
    self_rows: list[SelfComparisonRow] = []
    split_rows: list[SplitHalvesRow] = []
    for translation_kind in list_self_translation_kinds(graph_id):
        rule_rows = compare_by_rule(
            args, (language, *halves), translation_kind, pwn_senses
        )
        self_rows += rule_rows[0]
        split_rows += rule_rows[1]
    out_dir = get_self_comparison_dir(args.results_dir, graph_id, args.share)
    write_self_comparison(out_dir, self_rows)
    write_split_halves(out_dir, split_rows)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def find_size_penalty(share_name: str) -> int | None:
    """Return the size penalty of a grounding share, or None for random order."""
    if share_name == "random_order":
        return None
    return int(share_name.removeprefix("penalty_"))


def compare_by_rule(
    args: argparse.Namespace,
    languages: tuple[Language, Language, Language],
    translation_kind: str,
    pwn_senses: tuple[Sense, ...],
) -> tuple[list[SelfComparisonRow], list[SplitHalvesRow]]:
    """Run every analysis of the self comparison by one rule, and between the halves.

    languages holds the language from all runs, then from the first and
    the second half of the runs.
    """
    language, first_half, second_half = languages
    direction = make_self_direction(language, translation_kind, pwn_senses)
    split_direction = make_direction(
        SELF_DIRECTION, first_half, second_half, translation_kind, pwn_senses
    )
    self_rows = []
    split_rows = []
    for analysis in SELF_ANALYSES:
        role = ("self_comparison", args.graph, args.share, translation_kind)
        seed = derive_seed(args.seed, (*role, *analysis, "resampling"))
        row = measure_self_comparison(
            direction,
            translation_kind,
            analysis,
            args.resample_count,
            random.Random(seed),
        )
        split = measure_split_halves(split_direction, analysis)
        split_rows.append(
            SplitHalvesRow(
                translation_kind=translation_kind,
                analysis=analysis[0],
                band_count=analysis[1],
                preservation_index=row.measures.preservation_index,
                split_index=split.preservation_index,
            )
        )
        log_row(row)
        self_rows.append(row)
    return self_rows, split_rows


def read_pwn_senses_if_needed(
    args: argparse.Namespace, input_sha256: dict[str, str]
) -> tuple[Sense, ...]:
    """Read the PWN senses that a Wiktionary graph's nodes take, if it is one."""
    if parse_graph_path(args.graph).dictionary != "wkt":
        return ()
    return read_pwn_senses(args.processed_dir, PWN_SENSE_GRAPH, input_sha256)


def log_row(row: SelfComparisonRow) -> None:
    """Log one analysis: its rule, its name and its preservation index."""
    index = row.measures.preservation_index
    index_text = "undefined" if index is None else f"{index:.6f}"
    logging.info(
        f"{row.translation_kind}\t{row.analysis}\t{row.band_count}"
        f"\tpreservation_index\t{index_text}"
    )


if __name__ == "__main__":
    main()
