"""Measure the source swaps: PWN's or Wiktionary's grounding shares against one target.

See docs/comparison.md §9. For one grounding share, reads
pwn/shared/L1, jwn/all/L1 and wkt/pwn_shared/L1 and their grounding
results, as scripts/comparison/01_compare_languages.py reads a language, and the self
comparisons of the target graphs (scripts/comparison/02_compare_with_itself.py). For
each target graph (jwn/all/L1, and pwn/shared/L1 itself), each analysis
of source_swap.SWAP_ANALYSES and each cell rule of
source_swap.SWAP_CELL_RULES it measures, over the common source nodes,
the preservation index and the p-value with PWN's grounding shares and
with Wiktionary's, their difference and the reproduced share, both
indexes and their difference divided by the target's self comparison,
with the intervals of the same resamples
(src/defgraph/comparison/source_swap.py).
Every random generator gets a seed derived from the main seed and its
role. Writes source_swap.tsv into
<results dir>/comparison/source_swap/<share>/ (columns in
src/defgraph/comparison/source_swap_io.py) and the run record.

Example, with the main seed of the paper's runs (one line):
    uv run python scripts/comparison/07_measure_source_swap.py --share penalty_8
    --seed 326616542
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from defgraph.common.file_io import compute_sha256
from defgraph.common.options import read_count
from defgraph.common.run_record import now, start_logging, write_run_record
from defgraph.comparison.comparison_io import format_value
from defgraph.comparison.differences import MIN_RESAMPLE_COUNT, find_self_rule
from defgraph.comparison.directions import (
    SYNSET_TRANSLATION,
    Direction,
    Language,
    RunCounts,
)
from defgraph.comparison.language_io import read_language
from defgraph.comparison.self_comparison_io import (
    SELF_COMPARISON_FILE,
    get_self_comparison_dir,
    read_self_indexes,
)
from defgraph.comparison.source_swap import (
    SWAP_ANALYSES,
    SWAP_CELL_RULES,
    SWAP_TARGETS,
    SwapGenerators,
    SwapRow,
    find_swap_nodes,
    make_swap_directions,
    make_swap_shares,
    measure_source_swap,
)
from defgraph.comparison.source_swap_io import get_source_swap_dir, write_source_swap
from defgraph.graph.types import GraphId, format_graph_path
from defgraph.grounding.seeds import derive_seed

SHARE_NAMES = ("penalty_8", "penalty_16", "random_order")
PWN_SHARED = GraphId("pwn", "shared", "L1")
JWN_ALL = GraphId("jwn", "all", "L1")
WIKTIONARY = GraphId("wkt", "pwn_shared", "L1")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--share", required=True, choices=SHARE_NAMES, help="which grounding share"
    )
    parser.add_argument("--seed", type=int, required=True, help="the main seed")
    parser.add_argument(
        "--shuffle-count",
        type=read_count,
        default=10000,
        help="shuffles of each p-value (default: 10000)",
    )
    parser.add_argument(
        "--resample-count",
        type=read_count,
        default=2000,
        help="resamples of each interval, at least 2 (default: 2000)",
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
    # An interval needs two resamples; refuse fewer before any work.
    if args.resample_count < MIN_RESAMPLE_COUNT:
        parser.error(f"--resample-count must be at least {MIN_RESAMPLE_COUNT}")
    return args


def main() -> None:
    """Read the graphs, measure every source swap, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    input_sha256: dict[str, str] = {}
    languages = read_languages(args, input_sha256)
    directions_by_target = make_swap_directions(
        languages[PWN_SHARED], languages[JWN_ALL], languages[WIKTIONARY]
    )
    rows = []
    for target in SWAP_TARGETS:
        directions = directions_by_target[target]
        target_id = directions[0].target.graph.graph_id
        divisors = read_divisors(args, target_id, input_sha256)
        rows += measure_target(args, target, directions, divisors)
    out_dir = get_source_swap_dir(args.results_dir, args.share)
    write_source_swap(out_dir, rows)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def read_languages(
    args: argparse.Namespace, input_sha256: dict[str, str]
) -> dict[GraphId, Language]:
    """Read the three graphs and their grounding results."""
    folders = (args.processed_dir, args.results_dir)
    languages = {}
    for graph_id in (PWN_SHARED, JWN_ALL, WIKTIONARY):
        language, attempt, _ = read_language(
            folders, graph_id, args.share, input_sha256
        )
        logging.info(f"attempt_used\t{format_graph_path(graph_id)}\t{attempt}")
        languages[graph_id] = language
    return languages


def read_divisors(
    args: argparse.Namespace, target_id: GraphId, input_sha256: dict[str, str]
) -> dict[tuple[str, int], float | None]:
    """Return the target's self comparison index of every analysis, as divisors.

    Both sides take PWN's synsets, so the rule is the one of the comparisons
    from PWN into the target, as scripts/comparison/04_compare_differences.py
    finds it. An index that is not defined is None, which leaves the
    normalized values
    undefined; an analysis the self comparison lacks stops the run.
    """
    rule = find_self_rule(SYNSET_TRANSLATION, target_id)
    if rule is None:
        message = f"no self comparison of {target_id} divides by synsets"
        raise ValueError(message)
    self_indexes = read_self_indexes(args.results_dir, target_id, args.share)
    folder = get_self_comparison_dir(args.results_dir, target_id, args.share)
    path = folder / SELF_COMPARISON_FILE
    input_sha256[path.relative_to(args.results_dir).as_posix()] = compute_sha256(path)
    divisors: dict[tuple[str, int], float | None] = {}
    for analysis in SWAP_ANALYSES:
        key = (rule, *analysis)
        if key not in self_indexes:
            message = f"the self comparison of {target_id} has no {key}"
            raise ValueError(message)
        divisors[analysis] = self_indexes[key]
    return divisors


def measure_target(
    args: argparse.Namespace,
    target: str,
    directions: tuple[Direction, Direction],
    divisors: dict[tuple[str, int], float | None],
) -> list[SwapRow]:
    """Measure the swaps into one target graph, for each analysis and cell rule."""
    counts = RunCounts(
        shuffle_count=args.shuffle_count, resample_count=args.resample_count
    )
    rows = []
    for analysis in SWAP_ANALYSES:
        nodes = find_swap_nodes(directions, analysis[0])
        shares = make_swap_shares(directions, analysis, nodes)
        for cell_rule in SWAP_CELL_RULES:
            role = ("source_swap", target, args.share, *analysis, cell_rule)
            generators = make_generators(args.seed, role)
            measures = measure_source_swap(
                shares, cell_rule, counts, generators, divisors[analysis]
            )
            row = SwapRow(target, analysis[0], analysis[1], cell_rule, measures)
            log_row(row)
            rows.append(row)
    return rows


def make_generators(main_seed: int, role: tuple[str | int, ...]) -> SwapGenerators:
    """Return the generators of one source swap, each seeded by its role."""
    return SwapGenerators(
        resampling=random.Random(derive_seed(main_seed, (*role, "resampling"))),
        pwn_shuffles=random.Random(derive_seed(main_seed, (*role, "pwn", "shuffles"))),
        wkt_shuffles=random.Random(derive_seed(main_seed, (*role, "wkt", "shuffles"))),
    )


def log_row(row: SwapRow) -> None:
    """Log one row: nodes, both indexes, reproduced share, normalized difference."""
    measures = row.measures
    pwn_index, wkt_index = measures.preservation_indexes
    normalized_difference = format_value(measures.normalized_difference)
    logging.info(
        f"{row.target}\t{row.analysis}\t{row.band_count}\t{row.cell_rule}"
        f"\tcommon_source_node_count\t{measures.common_source_node_count}"
        f"\tpwn_preservation_index\t{format_value(pwn_index)}"
        f"\twkt_preservation_index\t{format_value(wkt_index)}"
        f"\treproduced_share\t{format_value(measures.reproduced_share)}"
        f"\tnormalized_difference\t{normalized_difference}"
    )


if __name__ == "__main__":
    main()
