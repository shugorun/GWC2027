"""Compare two comparisons from one source over their common source nodes.

See docs/comparison.md §6. For one grounding share, reads the graphs of
the pairs of differences.DIFFERENCE_PAIRS and their grounding results, as
scripts/comparison/01_compare_languages.py reads a language, and the self comparisons of
their target graphs (scripts/comparison/02_compare_with_itself.py). For each pair and
each analysis of differences.DIFFERENCE_ANALYSES (those of the self
comparison, then source_core) it finds the common source nodes, both
preservation indexes over them, both normalized indexes, the
normalized and raw differences with their difference intervals, and the
p-value of each comparison over the same nodes, so that a table can give
each index with the p-value of the same nodes, and each comparison's
contributions over the same nodes by group (cell_descriptions.py). Every
random generator gets a seed derived from the main seed and its role.
Writes differences.tsv, p_values.tsv and contributions.tsv into
<results dir>/comparison/differences/<share>/ (columns in
src/defgraph/comparison/normalization_io.py) and the run record.

Example, with the main seed of the paper's runs (one line):
    uv run python scripts/comparison/04_compare_differences.py --share penalty_8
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
from defgraph.comparison.cell_descriptions import name_components
from defgraph.comparison.comparison_io import format_value
from defgraph.comparison.differences import (
    DIFFERENCE_ANALYSES,
    DIFFERENCE_PAIRS,
    MIN_RESAMPLE_COUNT,
    ContributionsRow,
    DifferenceRow,
    PValueRow,
    find_measured_analysis,
    find_pair_contributions,
    find_pair_p_values,
    find_self_rule,
    list_pair_graphs,
    measure_difference,
)
from defgraph.comparison.directions import (
    PWN_SENSE_GRAPHS,
    TRANSLATION_KINDS,
    Direction,
    Language,
    find_direction_graphs,
    make_direction,
)
from defgraph.comparison.language_io import read_language
from defgraph.comparison.normalization_io import (
    DIFFERENCES_DIR,
    get_output_dir,
    write_differences,
    write_p_values,
    write_pair_contributions,
)
from defgraph.comparison.self_comparison import SELF_ANALYSES
from defgraph.comparison.self_comparison_io import (
    SELF_COMPARISON_FILE,
    get_self_comparison_dir,
    read_self_indexes,
)
from defgraph.graph.types import GraphId, Node, Sense, format_graph_path
from defgraph.grounding.seeds import derive_seed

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
    components = name_source_components(languages)
    rows: list[DifferenceRow] = []
    p_value_rows: list[PValueRow] = []
    contribution_rows: list[ContributionsRow] = []
    for pair, comparisons in DIFFERENCE_PAIRS.items():
        directions = []
        divisors = []
        for comparison, direction_name in comparisons:
            directions.append(
                make_named_direction(comparison, direction_name, languages)
            )
            divisors.append(
                read_divisors(args, comparison, direction_name, input_sha256)
            )
        pair_rows = measure_pair(
            args,
            (pair, comparisons),
            (directions[0], directions[1]),
            (divisors[0], divisors[1]),
            components[directions[0].source.graph.graph_id],
        )
        rows += pair_rows[0]
        p_value_rows += pair_rows[1]
        contribution_rows += pair_rows[2]
    out_dir = get_output_dir(args.results_dir, DIFFERENCES_DIR, args.share)
    write_differences(out_dir, rows)
    write_p_values(out_dir, p_value_rows)
    write_pair_contributions(out_dir, contribution_rows)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def measure_pair(
    args: argparse.Namespace,
    named_pair: tuple[str, tuple[tuple[str, str], tuple[str, str]]],
    pair_directions: tuple[Direction, Direction],
    divisors: tuple[
        dict[tuple[str, int], float | None], dict[tuple[str, int], float | None]
    ],
    source_components: dict[Node, str],
) -> tuple[list[DifferenceRow], list[PValueRow], list[ContributionsRow]]:
    """Measure one pair by every analysis: differences, p-values, contributions."""
    pair, comparisons = named_pair
    rows = []
    p_value_rows = []
    contribution_rows = []
    for analysis in DIFFERENCE_ANALYSES:
        seed = derive_seed(
            args.seed, ("differences", pair, args.share, *analysis, "resampling")
        )
        measured = find_measured_analysis(analysis)
        measures = measure_difference(
            pair_directions,
            analysis,
            (divisors[0][measured], divisors[1][measured]),
            args.resample_count,
            random.Random(seed),
        )
        row = DifferenceRow(
            pair=pair,
            analysis=analysis[0],
            band_count=analysis[1],
            comparisons=(comparisons[0], comparisons[1]),
            measures=measures,
        )
        log_row(row)
        rows.append(row)
        p_value_rows += measure_pair_p_values(
            args, named_pair, pair_directions, analysis
        )
        contribution_rows += find_pair_contributions(
            named_pair, pair_directions, analysis, source_components
        )
    return rows, p_value_rows, contribution_rows


def name_source_components(
    languages: dict[GraphId, Language],
) -> dict[GraphId, dict[Node, str]]:
    """Name the component of every cycle node of each graph, once per graph."""
    components = {}
    for graph_id, language in languages.items():
        components[graph_id] = name_components(language.graph)
    return components


def read_languages(
    args: argparse.Namespace, input_sha256: dict[str, str]
) -> dict[GraphId, Language]:
    """Read every graph of the pairs once, so both directions of a source share it."""
    folders = (args.processed_dir, args.results_dir)
    languages = {}
    for graph_id in list_pair_graphs():
        language, attempt, _ = read_language(
            folders, graph_id, args.share, input_sha256
        )
        logging.info(f"attempt_used\t{format_graph_path(graph_id)}\t{attempt}")
        languages[graph_id] = language
    return languages


def make_named_direction(
    comparison: str, direction_name: str, languages: dict[GraphId, Language]
) -> Direction:
    """Make one direction of a comparison from the languages read."""
    source_id, target_id = find_direction_graphs(comparison, direction_name)
    pwn_senses: tuple[Sense, ...] = ()
    if comparison in PWN_SENSE_GRAPHS:
        pwn_senses = languages[PWN_SENSE_GRAPHS[comparison]].senses
    return make_direction(
        direction_name,
        languages[source_id],
        languages[target_id],
        TRANSLATION_KINDS[comparison],
        pwn_senses,
    )


def read_divisors(
    args: argparse.Namespace,
    comparison: str,
    direction_name: str,
    input_sha256: dict[str, str],
) -> dict[tuple[str, int], float | None]:
    """Return the target's self comparison index of every analysis, as divisors.

    By the same headword every divisor is 1. An index that is not defined
    is None, which leaves the normalized values undefined; an analysis the
    self comparison lacks stops the run.
    """
    target_id = find_direction_graphs(comparison, direction_name)[1]
    rule = find_self_rule(TRANSLATION_KINDS[comparison], target_id)
    divisors: dict[tuple[str, int], float | None] = {}
    if rule is None:
        for analysis in SELF_ANALYSES:
            divisors[analysis] = SAME_HEADWORD_DIVISOR
        return divisors
    self_indexes = read_self_indexes(args.results_dir, target_id, args.share)
    folder = get_self_comparison_dir(args.results_dir, target_id, args.share)
    path = folder / SELF_COMPARISON_FILE
    input_sha256[path.relative_to(args.results_dir).as_posix()] = compute_sha256(path)
    for analysis in SELF_ANALYSES:
        key = (rule, *analysis)
        if key not in self_indexes:
            message = f"the self comparison of {target_id} has no {key}"
            raise ValueError(message)
        divisors[analysis] = self_indexes[key]
    return divisors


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
        role = ("differences", pair, args.share, *analysis, direction_name)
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
