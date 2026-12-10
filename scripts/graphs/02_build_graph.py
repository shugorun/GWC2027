"""Build the ten definition graphs from the dictionaries and the stored analysis.

Reads the senses and segments of both dictionaries (docs/preprocessing.md
§2) and the analysis that scripts/graphs/01_analyze_definitions.py stored, finds the
mentions at L0 and L1 (§5, §6), and puts together the ten graphs of
docs/graph_format.md §5. Every graph is checked on its own and against
the others before any is written. Each graph folder then gets its five
files, the run record and, last, its manifest. The counts of each graph
go to <results dir>/build_graph/<graph>/ with a run record of their own
(§7). Both run records list the SHA-256 of the dictionary files and of
the stored analysis, and copy the inputs of the analysis run records.

Example:
    uv run python scripts/graphs/02_build_graph.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from defgraph.build_graph.analysis_io import (
    STAGE,
    get_analysis_dir,
    list_analysis_files,
    read_analysis_inputs,
    read_checked_analysis,
)
from defgraph.build_graph.counts_io import write_graph_counts
from defgraph.build_graph.graphs import GraphCounts, count_graph, make_graph_parts
from defgraph.build_graph.inputs_io import (
    compute_input_sha256,
    get_database_path,
    get_wndb_dir,
    list_dictionary_files,
    read_segments,
)
from defgraph.build_graph.jwn_db import read_jwn_senses
from defgraph.build_graph.matching import Headwords, make_headwords
from defgraph.build_graph.mentions import find_mentions
from defgraph.build_graph.selection import (
    keep_jwn_senses,
    keep_pwn_senses,
    list_nodes,
    list_synsets,
)
from defgraph.build_graph.wndb import read_exception_lists, read_pwn_senses
from defgraph.common.file_io import remove_partial_files
from defgraph.common.run_record import (
    get_run_record_path,
    now,
    start_logging,
    write_run_record,
)
from defgraph.graph.checks import check_wordnet_graphs
from defgraph.graph.graph_io import (
    remove_manifest,
    write_graph_files,
    write_manifest,
)
from defgraph.graph.types import (
    LANGUAGE_BY_DICTIONARY,
    MULTI_TOKEN_MATCHINGS,
    SENSE_SELECTIONS,
    WORDNET_GRAPH_IDS,
    WORDNETS,
    GraphId,
    GraphParts,
    Pos,
    Sense,
    SenseSelection,
    WordNet,
    format_graph_path,
    get_graph_dir,
    get_results_dir,
)

SensesBySelection = dict[SenseSelection, tuple[Sense, ...]]


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="the folder of the dictionaries (default: data/raw)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("data/results"),
        help="the folder of the stored analysis and the counts (default: data/results)",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="the folder the graphs are written to (default: data/processed)",
    )
    return parser.parse_args()


def read_senses(raw_dir: Path) -> dict[WordNet, SensesBySelection]:
    """Read both dictionaries' senses and keep those of each sense selection.

    Parameters
    ----------
    raw_dir
        The folder of the dictionaries.

    Returns
    -------
    dict[WordNet, SensesBySelection]
        WordNet -> sense selection -> its senses.
    """
    jwn_senses = read_jwn_senses(get_database_path(raw_dir))
    jwn_by_selection: SensesBySelection = {}
    for selection in SENSE_SELECTIONS["jwn"]:
        jwn_by_selection[selection] = keep_jwn_senses(jwn_senses, selection)
    jwn_synsets = list_synsets(jwn_by_selection["all"])
    pwn_senses = read_pwn_senses(get_wndb_dir(raw_dir))
    pwn_by_selection: SensesBySelection = {}
    for selection in SENSE_SELECTIONS["pwn"]:
        kept = keep_pwn_senses(pwn_senses, selection, jwn_synsets)
        pwn_by_selection[selection] = kept
    return {"jwn": jwn_by_selection, "pwn": pwn_by_selection}


def read_headwords(
    raw_dir: Path, dictionary: WordNet, all_senses: tuple[Sense, ...]
) -> Headwords:
    """Collect the headwords that matching keys are looked up in.

    Parameters
    ----------
    raw_dir
        The folder of the dictionaries.
    dictionary
        "jwn" or "pwn".
    all_senses
        Every sense of the dictionary.

    Returns
    -------
    Headwords
        The lemmas of every headword by part of speech, and for PWN the
        exception lists that morphy reads.
    """
    exception_lists: dict[Pos, dict[str, tuple[str, ...]]] = {}
    if dictionary == "pwn":
        exception_lists = read_exception_lists(get_wndb_dir(raw_dir))
    language = LANGUAGE_BY_DICTIONARY[dictionary]
    return make_headwords(language, list_nodes(all_senses), exception_lists)


def build_dictionary_graphs(
    args: argparse.Namespace,
    dictionary: WordNet,
    senses_by_selection: SensesBySelection,
) -> tuple[dict[GraphId, GraphParts], dict[GraphId, GraphCounts]]:
    """Find the mentions of one dictionary and make its graphs and counts.

    Parameters
    ----------
    args
        The command line.
    dictionary
        "jwn" or "pwn".
    senses_by_selection
        The dictionary's senses of each sense selection.

    Returns
    -------
    tuple[dict[GraphId, GraphParts], dict[GraphId, GraphCounts]]
        The dictionary's graphs, and the counts of each.
    """
    segments, segment_events = read_segments(args.raw_dir, dictionary)
    analysis_dir = get_analysis_dir(args.results_dir, dictionary)
    tokens, analysis_events = read_checked_analysis(analysis_dir, segments)
    headwords = read_headwords(args.raw_dir, dictionary, senses_by_selection["all"])
    parts_by_id: dict[GraphId, GraphParts] = {}
    counts_by_id: dict[GraphId, GraphCounts] = {}
    for matching in MULTI_TOKEN_MATCHINGS:
        all_mentions, match_events = find_mentions(
            segments, tokens, headwords, matching
        )
        events = [*segment_events, *analysis_events, *match_events]
        for selection in SENSE_SELECTIONS[dictionary]:
            graph_id = GraphId(dictionary, selection, matching)
            senses = senses_by_selection[selection]
            parts = make_graph_parts(graph_id, senses, segments, all_mentions)
            parts_by_id[graph_id] = parts
            counts_by_id[graph_id] = count_graph(parts, events, all_mentions)
    return parts_by_id, counts_by_id


def list_input_sha256(args: argparse.Namespace) -> dict[str, str]:
    """Hash the dictionary files and the stored analysis, and add the analysis inputs.

    Parameters
    ----------
    args
        The command line.

    Returns
    -------
    dict[str, str]
        Path -> SHA-256 of every file the build reads, and of every file
        each stored analysis read (Stanza models, Sudachi files).

    Raises
    ------
    ValueError
        If an analysis read a file under the same path with other bytes
        than the build reads now.
    """
    paths = list_dictionary_files(args.raw_dir)
    for dictionary in WORDNETS:
        analysis_dir = get_analysis_dir(args.results_dir, dictionary)
        paths.extend(list_analysis_files(analysis_dir, dictionary))
    sha256_by_path = compute_input_sha256(paths)
    for dictionary in WORDNETS:
        analysis_dir = get_analysis_dir(args.results_dir, dictionary)
        for path, sha256 in read_analysis_inputs(analysis_dir).items():
            if sha256_by_path.get(path, sha256) != sha256:
                message = f"the {dictionary} analysis read another {path}"
                raise ValueError(message)
            sha256_by_path[path] = sha256
    return sha256_by_path


def remove_old_records(args: argparse.Namespace, graph_id: GraphId) -> None:
    """Delete the manifest of a graph and the run record of its counts.

    Without them, no reader accepts what an earlier run wrote.

    Parameters
    ----------
    args
        The command line.
    graph_id
        The graph.
    """
    remove_manifest(args.processed_dir, graph_id)
    out_dir = get_results_dir(args.results_dir, STAGE, graph_id)
    get_run_record_path(out_dir).unlink(missing_ok=True)


def remove_old_partial_files(args: argparse.Namespace, graph_id: GraphId) -> None:
    """Delete the partial files a stopped run left for a graph.

    A stray partial file would make write_manifest refuse the folder.

    Parameters
    ----------
    args
        The command line.
    graph_id
        The graph.
    """
    remove_partial_files(get_graph_dir(args.processed_dir, graph_id))
    remove_partial_files(get_results_dir(args.results_dir, STAGE, graph_id))


def write_graph(
    args: argparse.Namespace,
    parts: GraphParts,
    graph_counts: GraphCounts,
    record_values: tuple[str, dict[str, str]],
) -> str:
    """Write one checked graph, its counts and their run records, but no manifest.

    Parameters
    ----------
    args
        The command line.
    parts
        The graph.
    graph_counts
        Its counts.
    record_values
        When the run started, and the inputs' SHA-256 for the run records.

    Returns
    -------
    str
        The file name of the run record in the graph folder.
    """
    started_at, sha256_by_path = record_values
    graph_id = parts.graph.graph_id
    write_graph_files(args.processed_dir, parts)
    graph_dir = get_graph_dir(args.processed_dir, graph_id)
    record_path = write_run_record(graph_dir, vars(args), started_at, sha256_by_path)
    out_dir = get_results_dir(args.results_dir, STAGE, graph_id)
    write_graph_counts(out_dir, graph_counts)
    write_run_record(out_dir, vars(args), started_at, sha256_by_path)
    return record_path.name


def main() -> None:
    """Build, check and write the ten graphs and their counts."""
    start_logging()
    started_at = now()
    args = parse_args()
    sha256_by_path = list_input_sha256(args)
    senses = read_senses(args.raw_dir)
    parts_by_id: dict[GraphId, GraphParts] = {}
    counts_by_id: dict[GraphId, GraphCounts] = {}
    for dictionary in WORDNETS:
        dictionary_parts, dictionary_counts = build_dictionary_graphs(
            args, dictionary, senses[dictionary]
        )
        parts_by_id.update(dictionary_parts)
        counts_by_id.update(dictionary_counts)

    problems = check_wordnet_graphs(parts_by_id)
    if not problems.is_empty():
        for problem in problems.get_sorted_problems():
            logging.info(f"{problem.property_name}\t{problem.graph}\t{problem.detail}")
        message = f"the graphs break these properties: {sorted(problems.counts)}"
        raise ValueError(message)
    # Every manifest goes first and comes back last, so that a run stopped
    # half-way leaves no graph that a reader accepts next to older ones.
    for graph_id in WORDNET_GRAPH_IDS:
        remove_old_records(args, graph_id)
    for graph_id in WORDNET_GRAPH_IDS:
        remove_old_partial_files(args, graph_id)
    record_names: dict[GraphId, str] = {}
    record_values = (started_at, sha256_by_path)
    for graph_id in WORDNET_GRAPH_IDS:
        parts = parts_by_id[graph_id]
        graph_counts = counts_by_id[graph_id]
        record_names[graph_id] = write_graph(args, parts, graph_counts, record_values)
    for graph_id in WORDNET_GRAPH_IDS:
        write_manifest(args.processed_dir, graph_id, record_names[graph_id])
        log_sizes(parts_by_id[graph_id])


def log_sizes(parts: GraphParts) -> None:
    """Log the size of one graph, one "name<TAB>value" line each."""
    logging.info(f"graph\t{format_graph_path(parts.graph.graph_id)}")
    logging.info(f"node_count\t{len(parts.graph.nodes)}")
    logging.info(f"edge_count\t{len(parts.graph.edges)}")
    logging.info(f"segment_count\t{len(parts.segments)}")
    logging.info(f"mention_count\t{len(parts.mentions)}")


if __name__ == "__main__":
    main()
