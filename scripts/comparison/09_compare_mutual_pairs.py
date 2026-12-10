"""Count the mutual pairs of JWN that PWN and Wiktionary keep.

Reads pwn/shared/L1 and jwn/all/L1 (all five files) and the nodes, edges
and senses of wkt/pwn_shared/L1. It first checks that the edges of PWN and
JWN are those their mentions make, and that every Wiktionary node is a
PWN node. Then it counts the JWN mutual pairs kept in PWN and in
Wiktionary, with the Wiktionary nodes as English nodes
(src/defgraph/mutual_pairs/jwn_pairs.py), and compares the two shares on
the same pairs: for all JWN mutual pairs, then by where they lie in JWN
(a component of two nodes, the Core, another component). The JWN graph
must have one largest component. Writes jwn_pairs_kept.tsv
(src/defgraph/mutual_pairs/mutual_pairs_io.py) into
<results dir>/mutual_pairs/ and the run record.

Example:
    uv run python scripts/comparison/09_compare_mutual_pairs.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from defgraph.common.run_record import now, start_logging, write_run_record
from defgraph.comparison.translations import lend_pwn_senses
from defgraph.graph.graph_io import (
    list_file_sha256,
    read_graph,
    read_graph_parts,
    read_manifest,
    read_senses,
)
from defgraph.graph.types import (
    DefinitionGraph,
    GraphId,
    GraphParts,
    Sense,
    format_graph_path,
)
from defgraph.mutual_pairs.jwn_pairs import (
    JWN_PAIR_PLACES,
    KeptRow,
    make_translation_lookup,
    measure_jwn_pairs,
    place_pairs,
)
from defgraph.mutual_pairs.mutual_pairs_io import STAGE, write_jwn_pairs_kept
from defgraph.mutual_pairs.pairs import (
    check_edges_follow_mentions,
    check_nodes_are_included,
    find_mutual_pairs,
    index_synsets,
)

PWN_SHARED = GraphId("pwn", "shared", "L1")
JWN_ALL = GraphId("jwn", "all", "L1")
WIKTIONARY = GraphId("wkt", "pwn_shared", "L1")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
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
    return parser.parse_args()


def main() -> None:
    """Read the graphs, count the kept JWN mutual pairs, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    input_sha256: dict[str, str] = {}
    jwn_parts = read_parts(args.processed_dir, JWN_ALL, input_sha256)
    pwn_parts = read_parts(args.processed_dir, PWN_SHARED, input_sha256)
    wkt_graph, wkt_senses = read_wiktionary(args.processed_dir, input_sha256)
    check_nodes_are_included(wkt_graph.nodes, pwn_parts.graph.nodes)
    log_mutual_pair_counts((jwn_parts.graph, pwn_parts.graph, wkt_graph))
    jwn_index = index_synsets(jwn_parts.senses, jwn_parts.mentions)
    english_senses = lend_pwn_senses(wkt_senses, pwn_parts.senses)
    lookup = make_translation_lookup(jwn_index, english_senses)
    mutual_pairs = (
        frozenset(find_mutual_pairs(pwn_parts.graph.edges)),
        frozenset(find_mutual_pairs(wkt_graph.edges)),
    )
    placed = place_pairs(find_mutual_pairs(jwn_parts.graph.edges), jwn_parts.graph)
    rows = []
    for place in JWN_PAIR_PLACES:
        row = measure_jwn_pairs(placed[place], lookup, mutual_pairs)
        log_kept_row(place, row)
        rows.append((place, row))
    out_dir = args.results_dir / STAGE
    write_jwn_pairs_kept(out_dir, rows)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def read_parts(
    processed_dir: Path, graph_id: GraphId, input_sha256: dict[str, str]
) -> GraphParts:
    """Read all five files of a graph, check its edges, and list their hashes."""
    parts = read_graph_parts(processed_dir, graph_id)
    check_edges_follow_mentions(parts)
    input_sha256.update(list_file_sha256(read_manifest(processed_dir, graph_id)))
    return parts


def read_wiktionary(
    processed_dir: Path, input_sha256: dict[str, str]
) -> tuple[DefinitionGraph, tuple[Sense, ...]]:
    """Read the nodes, edges and senses of wkt/pwn_shared/L1.

    Its segments and mentions are not needed, so they are not read.
    """
    graph = read_graph(processed_dir, WIKTIONARY)
    senses = read_senses(processed_dir, WIKTIONARY)
    input_sha256.update(list_file_sha256(read_manifest(processed_dir, WIKTIONARY)))
    return graph, senses


def log_mutual_pair_counts(graphs: tuple[DefinitionGraph, ...]) -> None:
    """Log the number of mutual pairs of each graph."""
    for graph in graphs:
        name = format_graph_path(graph.graph_id)
        logging.info(f"mutual_pairs\t{name}\t{len(find_mutual_pairs(graph.edges))}")


def log_kept_row(place: str, row: KeptRow) -> None:
    """Log how many JWN mutual pairs of one place PWN and Wiktionary keep."""
    counts = row.counts
    logging.info(
        f"jwn_pairs_kept\t{place}\t{row.jwn_pair_count}\t{counts.pair_count}"
        f"\tpwn\t{counts.both_count + counts.pwn_only_count}"
        f"\twkt\t{counts.both_count + counts.wkt_only_count}"
    )


if __name__ == "__main__":
    main()
