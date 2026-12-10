"""Build the six Wiktionary graphs from the dump and the stored analysis.

Reads the English entries of the wiktextract dump and keeps, cleans and
numbers their senses (docs/wiktionary.md), reads the analysis that
`graphs/01_analyze_definitions.py --dictionary wkt` stored, and finds the mentions at
L0 and L1 with the English rules of the WordNet preprocessing and PWN's
exception lists (docs/preprocessing.md §5, §6). wkt/pwn_all and
wkt/pwn_shared keep the senses of the headwords that are nodes of pwn/all
and pwn/shared, read from the processed folder (docs/graph_format.md §1).
Every graph is checked before any is written. Each graph folder then gets
its five files, the run record and, last, its manifest. The counts of each
graph go to <results dir>/build_graph/<graph>/, and the counts of reading
the dump and the page title of every sense (titles.tsv) to
<results dir>/build_graph/wkt/, each with a run record that lists the
SHA-256 of every input.

Example:
    uv run python scripts/graphs/03_build_wiktionary_graphs.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from defgraph.build_graph.analysis_io import (
    STAGE,
    check_analyzed_segments,
    get_analysis_dir,
    iterate_tokens,
    list_analysis_files,
    read_analysis_inputs,
    read_events,
)
from defgraph.build_graph.counts_io import write_counts, write_graph_counts
from defgraph.build_graph.graphs import GraphCounts, count_graph, make_graph_parts
from defgraph.build_graph.inputs_io import compute_input_sha256, get_wndb_dir
from defgraph.build_graph.matching import make_headwords
from defgraph.build_graph.mentions import find_mentions_in_chunks
from defgraph.build_graph.selection import list_nodes
from defgraph.build_graph.wiktionary import (
    WiktionaryDictionary,
    keep_senses_of_nodes,
    keep_wiktionary_senses,
)
from defgraph.build_graph.wiktionary_io import (
    get_dump_path,
    read_english_entries,
    write_titles,
)
from defgraph.build_graph.wndb import FILE_WORDS, read_exception_lists
from defgraph.common.file_io import remove_partial_files
from defgraph.common.run_record import (
    get_run_record_path,
    now,
    start_logging,
    write_run_record,
)
from defgraph.graph.checks import check_wiktionary_graphs
from defgraph.graph.graph_io import (
    list_file_sha256,
    read_graph,
    read_manifest,
    remove_manifest,
    write_graph_files,
    write_manifest,
)
from defgraph.graph.types import (
    LANGUAGE_BY_DICTIONARY,
    MULTI_TOKEN_MATCHINGS,
    PARTS_OF_SPEECH,
    PWN_SELECTION_KEPT_BY,
    SENSE_SELECTIONS,
    WIKTIONARY_GRAPH_IDS,
    DefinitionGraph,
    Dictionary,
    GraphId,
    GraphParts,
    format_graph_path,
    get_graph_dir,
    get_results_dir,
)

DICTIONARY: Dictionary = "wkt"
# Segments matched together: the tokens of about a million Wiktionary
# segments do not fit in memory at once, those of this many do.
CHUNK_SEGMENT_COUNT = 20000


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="the folder of the dump and of PWN's files (default: data/raw)",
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
        help="the folder that holds every graph (default: data/processed)",
    )
    return parser.parse_args()


def list_pwn_graph_ids() -> list[GraphId]:
    """List the PWN graphs whose nodes the Wiktionary selections keep."""
    pwn_ids = []
    for pwn_selection in PWN_SELECTION_KEPT_BY.values():
        for matching in MULTI_TOKEN_MATCHINGS:
            pwn_ids.append(GraphId("pwn", pwn_selection, matching))
    return pwn_ids


def list_input_sha256(args: argparse.Namespace) -> dict[str, str]:
    """Hash every input of the build and add the inputs of the stored analysis.

    Parameters
    ----------
    args
        The command line.

    Returns
    -------
    dict[str, str]
        Path -> SHA-256 of the dump, PWN's exception lists, the stored
        analysis and every file the analysis read, and of the five files of
        each PWN graph read (named by their graph path).

    Raises
    ------
    ValueError
        If the analysis read a file under the same path with other bytes
        than the build reads now.
    """
    paths = [get_dump_path(args.raw_dir)]
    for pos in PARTS_OF_SPEECH:
        paths.append(get_wndb_dir(args.raw_dir) / f"{FILE_WORDS[pos]}.exc")
    analysis_dir = get_analysis_dir(args.results_dir, DICTIONARY)
    paths.extend(list_analysis_files(analysis_dir, DICTIONARY))
    sha256_by_path = compute_input_sha256(paths)
    for path, sha256 in read_analysis_inputs(analysis_dir).items():
        if sha256_by_path.get(path, sha256) != sha256:
            message = f"the Wiktionary analysis read another {path}"
            raise ValueError(message)
        sha256_by_path[path] = sha256
    for pwn_id in list_pwn_graph_ids():
        manifest = read_manifest(args.processed_dir, pwn_id)
        sha256_by_path.update(list_file_sha256(manifest))
    return sha256_by_path


def read_pwn_graphs(processed_dir: Path) -> dict[GraphId, DefinitionGraph]:
    """Read the nodes and edges of pwn/all and pwn/shared, in L0 and L1.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.

    Returns
    -------
    dict[GraphId, DefinitionGraph]
        Each of the four graphs.
    """
    pwn_graphs = {}
    for pwn_id in list_pwn_graph_ids():
        pwn_graphs[pwn_id] = read_graph(processed_dir, pwn_id)
    return pwn_graphs


def build_graphs(
    args: argparse.Namespace,
    dictionary: WiktionaryDictionary,
    pwn_graphs: dict[GraphId, DefinitionGraph],
) -> tuple[dict[GraphId, GraphParts], dict[GraphId, GraphCounts]]:
    """Find the mentions and make the six graphs and their counts.

    Parameters
    ----------
    args
        The command line.
    dictionary
        The senses and segments of wkt/all.
    pwn_graphs
        pwn/all and pwn/shared, in L0 and L1.

    Returns
    -------
    tuple[dict[GraphId, GraphParts], dict[GraphId, GraphCounts]]
        The six graphs, and the counts of each.
    """
    analysis_dir = get_analysis_dir(args.results_dir, DICTIONARY)
    check_analyzed_segments(analysis_dir, dictionary.segments)
    analysis_events = read_events(analysis_dir)
    # Wiktionary's definitions are English, so the matching follows the
    # English rules and morphy reads PWN's exception lists, as for PWN.
    exception_lists = read_exception_lists(get_wndb_dir(args.raw_dir))
    language = LANGUAGE_BY_DICTIONARY[DICTIONARY]
    headwords = make_headwords(language, list_nodes(dictionary.senses), exception_lists)
    parts_by_id: dict[GraphId, GraphParts] = {}
    counts_by_id: dict[GraphId, GraphCounts] = {}
    for matching in MULTI_TOKEN_MATCHINGS:
        tokens = iterate_tokens(analysis_dir)
        all_mentions, match_events = find_mentions_in_chunks(
            dictionary.segments, tokens, headwords, matching, CHUNK_SEGMENT_COUNT
        )
        events = [*analysis_events, *match_events]
        for selection in SENSE_SELECTIONS[DICTIONARY]:
            graph_id = GraphId(DICTIONARY, selection, matching)
            senses = dictionary.senses
            if selection in PWN_SELECTION_KEPT_BY:
                pwn_id = GraphId("pwn", PWN_SELECTION_KEPT_BY[selection], matching)
                senses = keep_senses_of_nodes(senses, pwn_graphs[pwn_id].nodes)
            parts = make_graph_parts(
                graph_id, senses, dictionary.segments, all_mentions
            )
            parts_by_id[graph_id] = parts
            counts_by_id[graph_id] = count_graph(parts, events, all_mentions)
        # The events of one level are counted now; letting them go before
        # the next level is matched keeps the two out of memory together.
        del events, match_events
    return parts_by_id, counts_by_id


def remove_old_outputs(args: argparse.Namespace) -> None:
    """Delete every manifest, run record and partial file of an earlier run.

    Without them, no reader accepts what an earlier run wrote, and no stray
    partial file makes write_manifest refuse a folder.

    Parameters
    ----------
    args
        The command line.
    """
    get_run_record_path(get_reading_dir(args.results_dir)).unlink(missing_ok=True)
    for graph_id in WIKTIONARY_GRAPH_IDS:
        remove_manifest(args.processed_dir, graph_id)
        out_dir = get_results_dir(args.results_dir, STAGE, graph_id)
        get_run_record_path(out_dir).unlink(missing_ok=True)
    for graph_id in WIKTIONARY_GRAPH_IDS:
        remove_partial_files(get_graph_dir(args.processed_dir, graph_id))
        remove_partial_files(get_results_dir(args.results_dir, STAGE, graph_id))


def get_reading_dir(results_dir: Path) -> Path:
    """Return the folder of the counts of reading the dump: .../build_graph/wkt."""
    return results_dir / STAGE / DICTIONARY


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
    """Build, check and write the six Wiktionary graphs and their counts."""
    start_logging()
    started_at = now()
    args = parse_args()
    sha256_by_path = list_input_sha256(args)
    entries = read_english_entries(get_dump_path(args.raw_dir))
    dictionary = keep_wiktionary_senses(entries)
    pwn_graphs = read_pwn_graphs(args.processed_dir)
    parts_by_id, counts_by_id = build_graphs(args, dictionary, pwn_graphs)

    problems = check_wiktionary_graphs(parts_by_id, pwn_graphs)
    if not problems.is_empty():
        for problem in problems.get_sorted_problems():
            logging.info(f"{problem.property_name}\t{problem.graph}\t{problem.detail}")
        message = f"the graphs break these properties: {sorted(problems.counts)}"
        raise ValueError(message)
    # Every manifest goes first and comes back last, so that a run stopped
    # half-way leaves no graph that a reader accepts next to older ones.
    remove_old_outputs(args)
    reading_dir = get_reading_dir(args.results_dir)
    write_counts(reading_dir, dictionary.counts)
    write_titles(reading_dir, dictionary.titles)
    write_run_record(reading_dir, vars(args), started_at, sha256_by_path)
    record_names: dict[GraphId, str] = {}
    record_values = (started_at, sha256_by_path)
    for graph_id in WIKTIONARY_GRAPH_IDS:
        graph_counts = counts_by_id[graph_id]
        parts = parts_by_id[graph_id]
        record_names[graph_id] = write_graph(args, parts, graph_counts, record_values)
    for graph_id in WIKTIONARY_GRAPH_IDS:
        write_manifest(args.processed_dir, graph_id, record_names[graph_id])
        log_sizes(parts_by_id[graph_id])
    for name in sorted(dictionary.counts):
        logging.info(f"{name}\t{dictionary.counts[name]}")


def log_sizes(parts: GraphParts) -> None:
    """Log the size of one graph, one "name<TAB>value" line each."""
    logging.info(f"graph\t{format_graph_path(parts.graph.graph_id)}")
    logging.info(f"node_count\t{len(parts.graph.nodes)}")
    logging.info(f"edge_count\t{len(parts.graph.edges)}")
    logging.info(f"segment_count\t{len(parts.segments)}")
    logging.info(f"mention_count\t{len(parts.mentions)}")


if __name__ == "__main__":
    main()
