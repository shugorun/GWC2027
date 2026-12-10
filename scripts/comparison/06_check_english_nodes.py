"""Check the comparisons with the English nodes limited to those of both dictionaries.

See docs/comparison.md §7. For one grounding share, reads pwn/shared/L1,
jwn/all/L1 and wkt/pwn_shared/L1 and their grounding results, as
scripts/comparison/01_compare_languages.py reads a language, and the self comparisons
of jwn/all/L1 and wkt/pwn_shared/L1 (scripts/comparison/02_compare_with_itself.py).
PWN keeps only the senses of its English nodes, the nodes of
wkt/pwn_shared/L1 (src/defgraph/comparison/english_nodes.py). For each
pair of english_nodes.ENGLISH_NODE_PAIRS and each analysis of
self_comparison.SELF_ANALYSES it measures what
scripts/comparison/04_compare_differences.py measures, the self index
of jwn_to_pwn being the self comparison of PWN
with its English nodes only, and the p-value of each direction over the
pair's common source nodes. Every random generator gets a seed derived
from the main seed and its role. Writes differences.tsv and p_values.tsv
into <results dir>/comparison/english_nodes_check/<share>/ (columns in
src/defgraph/comparison/english_nodes_io.py) and the run record.

Example, with the main seed of the paper's runs (one line):
    uv run python scripts/comparison/06_check_english_nodes.py --share penalty_8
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
from defgraph.comparison.comparison_io import STAGE, format_value
from defgraph.comparison.differences import (
    MIN_RESAMPLE_COUNT,
    DifferenceRow,
    PValueRow,
    find_pair_p_values,
    find_self_rule,
    measure_difference,
)
from defgraph.comparison.directions import (
    PWN_HEADWORD_TRANSLATION,
    SYNSET_TRANSLATION,
    Direction,
)
from defgraph.comparison.english_nodes import (
    ENGLISH_NODE_PAIRS,
    EnglishNodeLanguages,
    find_english_self_index,
    make_english_node_directions,
    make_english_node_languages,
)
from defgraph.comparison.english_nodes_io import ENGLISH_NODES_CHECK_DIR
from defgraph.comparison.language_io import read_language
from defgraph.comparison.normalization_io import write_differences, write_p_values
from defgraph.comparison.self_comparison import SELF_ANALYSES
from defgraph.comparison.self_comparison_io import (
    SELF_COMPARISON_FILE,
    get_self_comparison_dir,
    read_self_indexes,
)
from defgraph.graph.types import GraphId, format_graph_path
from defgraph.grounding.seeds import derive_seed

SHARE_NAMES = ("penalty_8", "penalty_16", "random_order")
PWN_SHARED = GraphId("pwn", "shared", "L1")
JWN_ALL = GraphId("jwn", "all", "L1")
WIKTIONARY = GraphId("wkt", "pwn_shared", "L1")
# The translation each direction uses, which picks the rule of the target's
# self comparison that divides it.
TRANSLATION_KINDS = {
    "jwn_to_pwn": SYNSET_TRANSLATION,
    "jwn_to_wkt": PWN_HEADWORD_TRANSLATION,
    "pwn_to_jwn": SYNSET_TRANSLATION,
    "pwn_to_wkt": PWN_HEADWORD_TRANSLATION,
}
# The target graph of each direction whose divisor is read from a file;
# jwn_to_pwn is divided by the self comparison computed here.
READ_DIVISOR_TARGETS = {
    "jwn_to_wkt": WIKTIONARY,
    "pwn_to_jwn": JWN_ALL,
    "pwn_to_wkt": WIKTIONARY,
}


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
        help="resamples of each difference interval, at least 2 (default: 2000)",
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
    """Read the graphs, measure every pair and analysis, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    input_sha256: dict[str, str] = {}
    languages = read_languages(args, input_sha256)
    directions = make_english_node_directions(languages)
    divisors = read_divisors(args, input_sha256)
    difference_rows = []
    p_value_rows = []
    for pair, comparisons in ENGLISH_NODE_PAIRS.items():
        pair_directions = (directions[comparisons[0][1]], directions[comparisons[1][1]])
        for analysis in SELF_ANALYSES:
            self_indexes = (
                find_divisor(languages, divisors, comparisons[0][1], analysis),
                find_divisor(languages, divisors, comparisons[1][1], analysis),
            )
            role = ("english_nodes_check", pair, args.share, *analysis)
            measures = measure_difference(
                pair_directions,
                analysis,
                self_indexes,
                args.resample_count,
                random.Random(derive_seed(args.seed, (*role, "resampling"))),
            )
            row = DifferenceRow(
                pair=pair,
                analysis=analysis[0],
                band_count=analysis[1],
                comparisons=comparisons,
                measures=measures,
            )
            log_row(row)
            difference_rows.append(row)
            p_value_rows += measure_pair_p_values(
                args, (pair, comparisons), pair_directions, analysis
            )
    out_dir = args.results_dir / STAGE / ENGLISH_NODES_CHECK_DIR / args.share
    write_differences(out_dir, difference_rows)
    write_p_values(out_dir, p_value_rows)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def read_languages(
    args: argparse.Namespace, input_sha256: dict[str, str]
) -> EnglishNodeLanguages:
    """Read the three graphs, and give PWN its English nodes only."""
    folders = (args.processed_dir, args.results_dir)
    languages = []
    for graph_id in (PWN_SHARED, JWN_ALL, WIKTIONARY):
        language, attempt, _ = read_language(
            folders, graph_id, args.share, input_sha256
        )
        logging.info(f"attempt_used\t{format_graph_path(graph_id)}\t{attempt}")
        languages.append(language)
    english_node_languages = make_english_node_languages(*languages)
    english_node_count = len(languages[2].graph.nodes)
    logging.info(f"english_nodes\t{english_node_count}")
    return english_node_languages


def read_divisors(
    args: argparse.Namespace, input_sha256: dict[str, str]
) -> dict[tuple[str, str, int], float | None]:
    """Return the self indexes of every direction whose divisor is read.

    The keys are (direction, analysis kind, number of bands). An index
    that is not defined is None; an analysis the self comparison lacks
    stops the run.
    """
    divisors: dict[tuple[str, str, int], float | None] = {}
    for direction_name, target_id in READ_DIVISOR_TARGETS.items():
        rule = find_self_rule(TRANSLATION_KINDS[direction_name], target_id)
        self_indexes = read_self_indexes(args.results_dir, target_id, args.share)
        folder = get_self_comparison_dir(args.results_dir, target_id, args.share)
        path = folder / SELF_COMPARISON_FILE
        relative_path = path.relative_to(args.results_dir).as_posix()
        input_sha256[relative_path] = compute_sha256(path)
        for analysis in SELF_ANALYSES:
            key = (rule, *analysis)
            if key not in self_indexes:
                message = f"the self comparison of {target_id} has no {key}"
                raise ValueError(message)
            divisors[(direction_name, *analysis)] = self_indexes[key]
    return divisors


def find_divisor(
    languages: EnglishNodeLanguages,
    divisors: dict[tuple[str, str, int], float | None],
    direction_name: str,
    analysis: tuple[str, int],
) -> float | None:
    """Return the self index that divides one direction's index."""
    if direction_name == "jwn_to_pwn":
        return find_english_self_index(languages.pwn, analysis)
    return divisors[(direction_name, *analysis)]


def measure_pair_p_values(
    args: argparse.Namespace,
    named_pair: tuple[str, tuple[tuple[str, str], tuple[str, str]]],
    pair_directions: tuple[Direction, Direction],
    analysis: tuple[str, int],
) -> list[PValueRow]:
    """Return the p-value of both directions of a pair over its common nodes.

    Each direction's shuffles get a seed of their own.
    """
    pair, comparisons = named_pair
    generators = []
    for _, direction_name in comparisons:
        role = ("english_nodes_check", pair, args.share, *analysis, direction_name)
        generators.append(random.Random(derive_seed(args.seed, (*role, "shuffles"))))
    return find_pair_p_values(
        named_pair,
        pair_directions,
        analysis,
        args.shuffle_count,
        (generators[0], generators[1]),
    )


def log_row(row: DifferenceRow) -> None:
    """Log one pair and analysis: the nodes and the normalized difference."""
    measures = row.measures
    logging.info(
        f"{row.pair}\t{row.analysis}\t{row.band_count}"
        f"\tcommon_source_node_count\t{measures.common_source_node_count}"
        f"\tnormalized_difference\t{format_value(measures.normalized_difference)}"
    )


if __name__ == "__main__":
    main()
