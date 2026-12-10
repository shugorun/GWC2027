"""Check the normalization where the range of senses alone differs.

See docs/comparison.md §7. pwn/all/L1 and pwn/shared/L1 describe the same
headwords with more and fewer senses. From pwn/all/L1 to pwn/shared/L1,
the same headword needs no normalization, so the index by synsets divided
by the self comparison of pwn/shared/L1 should come close to the index by
the same headword, and closer than divided by the self comparison of
pwn/all/L1. For one grounding share this script reads both graphs and
their grounding results, as scripts/comparison/01_compare_languages.py reads a
language, and for each analysis of directions.list_analyses measures,
each with its Monte Carlo error: the index by synsets and by the same
headword over the source nodes both rules keep and over those of them all
of whose senses lie in shared synsets; the self comparison of
pwn/shared/L1 over all its nodes and over the same nodes; and that of
pwn/all/L1 over all its nodes. It also counts how many source nodes have
senses outside the shared synsets. Both rules are
measured on the same nodes, so that the gap between them comes from the
rule alone: core_only would otherwise keep, by synsets only, a node whose
synonym, not itself, lies in the target Core. Every random generator gets a seed
derived from the main seed and its role. Writes sense_range_check.tsv and
outside_senses.tsv into <results dir>/comparison/sense_range_check/<share>/
(columns in src/defgraph/comparison/sense_ranges_io.py) and the run
record.

Example, with the main seed of the paper's runs (one line):
    uv run python scripts/comparison/05_check_sense_range.py --share penalty_8
    --seed 326616542
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from defgraph.common.options import read_count
from defgraph.common.run_record import now, start_logging, write_run_record
from defgraph.comparison.comparison_io import STAGE
from defgraph.comparison.directions import (
    MAIN_COMPARISON,
    SAME_HEADWORD_TRANSLATION,
    SYNSET_TRANSLATION,
    Direction,
    list_analyses,
    make_direction,
)
from defgraph.comparison.language_io import read_language
from defgraph.comparison.self_comparison import MIN_RESAMPLE_COUNT, make_self_direction
from defgraph.comparison.sense_ranges import (
    RestrictedMeasures,
    count_outside_senses,
    find_kept_nodes,
    find_outside_nodes,
    find_synsets,
    measure_restricted,
)
from defgraph.comparison.sense_ranges_io import (
    SENSE_RANGE_CHECK_DIR,
    SenseRangeRow,
    write_sense_range_check,
)
from defgraph.graph.types import GraphId, Node
from defgraph.grounding.seeds import derive_seed

SHARE_NAMES = ("penalty_8", "penalty_16", "random_order")
PWN_ALL = GraphId("pwn", "all", "L1")
PWN_SHARED = GraphId("pwn", "shared", "L1")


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
        "--resample-count",
        type=read_count,
        default=1000,
        help="resamples of each Monte Carlo error, at least 2 (default: 1000)",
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
    """Read both graphs, measure every analysis both ways, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    input_sha256: dict[str, str] = {}
    folders = (args.processed_dir, args.results_dir)
    pwn_all, _, _ = read_language(folders, PWN_ALL, args.share, input_sha256)
    pwn_shared, _, _ = read_language(folders, PWN_SHARED, args.share, input_sha256)
    shared_synsets = find_synsets(pwn_shared.senses)
    outside_nodes, inside_nodes = find_outside_nodes(pwn_all.senses, shared_synsets)
    directions = (
        make_direction("all_to_shared", pwn_all, pwn_shared, SYNSET_TRANSLATION),
        make_direction("all_to_shared", pwn_all, pwn_shared, SAME_HEADWORD_TRANSLATION),
        make_self_direction(pwn_shared, SYNSET_TRANSLATION, ()),
        make_self_direction(pwn_all, SYNSET_TRANSLATION, ()),
    )
    rows = []
    for analysis in list_analyses(MAIN_COMPARISON, args.share):
        rows += check_analysis(args, directions, analysis, outside_nodes)
    counts = count_outside_senses(directions[0], outside_nodes, inside_nodes)
    logging.info(f"kept_outside_node_count\t{counts.kept_outside_node_count}")
    out_dir = args.results_dir / STAGE / SENSE_RANGE_CHECK_DIR / args.share
    write_sense_range_check(out_dir, rows, counts)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def check_analysis(
    args: argparse.Namespace,
    directions: tuple[Direction, Direction, Direction, Direction],
    analysis: tuple[str, int],
    outside_nodes: frozenset[Node],
) -> list[SenseRangeRow]:
    """Measure one analysis over the nodes both rules keep and the shared-sense ones.

    directions holds the direction by synsets, by the same headword, and
    the self comparisons of pwn/shared/L1 (the target) and pwn/all/L1 (the
    source), both by synsets.
    """
    by_synset, by_headword, itself, source_itself = directions
    kept_nodes = find_kept_nodes(by_synset, analysis[0])
    kept_nodes &= find_kept_nodes(by_headword, analysis[0])
    shared_sense_nodes = frozenset(kept_nodes - outside_nodes)
    all_self = measure(args, (itself, "self", "all"), analysis, None)
    # Over all its nodes, as the target's self comparison divides.
    source_self = measure(args, (source_itself, "source_self", "all"), analysis, None)
    rows = []
    for nodes_name, allowed_nodes in (
        ("all", frozenset(kept_nodes)),
        ("only_shared_senses", shared_sense_nodes),
    ):
        synset = measure(
            args, (by_synset, "synset", nodes_name), analysis, allowed_nodes
        )
        headword = measure(
            args, (by_headword, "headword", nodes_name), analysis, allowed_nodes
        )
        # Both rules keep every allowed node, since each was kept by both.
        if synset.source_node_count != headword.source_node_count:
            message = f"the two rules keep different nodes for {analysis}"
            raise ValueError(message)
        same_nodes_self = all_self
        if nodes_name != "all":
            same_nodes_self = measure(
                args, (itself, "self", nodes_name), analysis, allowed_nodes
            )
        rows.append(
            SenseRangeRow(
                analysis=analysis[0],
                band_count=analysis[1],
                source_nodes=nodes_name,
                synset=synset,
                headword=headword,
                target_self=all_self,
                same_nodes_self=same_nodes_self,
                source_self=source_self,
            )
        )
        logging.info(f"checked\t{analysis[0]}\t{analysis[1]}\t{nodes_name}")
    return rows


def measure(
    args: argparse.Namespace,
    named_direction: tuple[Direction, str, str],
    analysis: tuple[str, int],
    allowed_nodes: frozenset[Node] | None,
) -> RestrictedMeasures:
    """Measure one direction, named by its rule and nodes for its seed."""
    direction, rule_name, nodes_name = named_direction
    role = ("sense_range_check", args.share, rule_name, nodes_name, *analysis)
    generator = random.Random(derive_seed(args.seed, (*role, "resampling")))
    return measure_restricted(
        direction, analysis, allowed_nodes, args.resample_count, generator
    )


if __name__ == "__main__":
    main()
