"""Read one language of a comparison: its graph, senses and grounding results.

Every script that compares two graphs reads a language the same way: the
graph and senses from the processed folder, and the last attempt of the
grounding run of the chosen grounding share. The files are checked against
what the code recomputes before any measure is taken.
"""

from __future__ import annotations

from pathlib import Path

from defgraph.comparison.comparison_io import (
    find_last_attempt,
    get_grounding_dir,
    list_grounding_sha256,
    list_snapshot_paths,
    read_core_nodes,
    read_last_attempt_flags,
    read_shares,
    read_snapshots,
)
from defgraph.comparison.consistency import (
    check_checked_attempt,
    check_core_nodes,
    check_shares_file,
)
from defgraph.comparison.directions import CoreSnapshots, Language, make_language
from defgraph.graph.graph_io import (
    list_file_sha256,
    read_graph,
    read_manifest,
    read_senses,
)
from defgraph.graph.types import GraphId, Sense
from defgraph.grounding.runs import BATCHES_PER_CHAIN, CHAIN_COUNT


def read_pwn_senses(
    processed_dir: Path, graph_id: GraphId, input_sha256: dict[str, str]
) -> tuple[Sense, ...]:
    """Read the senses that Wiktionary nodes take, and list the graph's hashes.

    Parameters
    ----------
    processed_dir
        The processed folder.
    graph_id
        A PWN graph (directions.PWN_SENSE_GRAPHS).
    input_sha256
        Filled with the SHA-256 of every file of the graph, by path.

    Returns
    -------
    tuple[Sense, ...]
        The graph's senses, in the order of senses.tsv.
    """
    senses = read_senses(processed_dir, graph_id)
    input_sha256.update(list_file_sha256(read_manifest(processed_dir, graph_id)))
    return senses


def read_language(
    folders: tuple[Path, Path],
    graph_id: GraphId,
    share_name: str,
    input_sha256: dict[str, str],
) -> tuple[Language, int, int]:
    """Read one graph and its grounding results, check them, and list their hashes.

    Parameters
    ----------
    folders
        The processed folder and the results folder.
    graph_id
        The graph.
    share_name
        penalty_8, penalty_16 or random_order.
    input_sha256
        Filled with the SHA-256 of every file read, by path.

    Returns
    -------
    tuple[Language, int, int]
        The language, the attempt whose snapshots were used, and the number
        of checks that flagged in that attempt.
    """
    processed_dir, results_dir = folders
    size_penalty = None
    if share_name != "random_order":
        size_penalty = int(share_name.removeprefix("penalty_"))
    graph = read_graph(processed_dir, graph_id)
    senses = read_senses(processed_dir, graph_id)
    grounding_dir = get_grounding_dir(results_dir, graph_id, share_name)
    attempt = find_last_attempt(grounding_dir)
    is_pooled = size_penalty is None
    batches_per_run = (
        BATCHES_PER_CHAIN // CHAIN_COUNT if is_pooled else BATCHES_PER_CHAIN
    )
    snapshots = CoreSnapshots(
        packed_runs=read_snapshots(list_snapshot_paths(grounding_dir, attempt)),
        batches_per_run=batches_per_run,
        is_pooled=is_pooled,
    )
    language = make_language(graph, senses, size_penalty, snapshots)
    check_core_nodes(read_core_nodes(grounding_dir), language)
    check_shares_file(read_shares(grounding_dir), language)
    checked_attempt, flag_count = read_last_attempt_flags(grounding_dir)
    check_checked_attempt(checked_attempt, attempt, is_chains=not is_pooled)
    input_sha256.update(list_file_sha256(read_manifest(processed_dir, graph_id)))
    input_sha256.update(list_grounding_sha256(results_dir, grounding_dir, attempt))
    return language, attempt, flag_count
