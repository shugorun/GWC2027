"""Read the grounding results a comparison needs, and write its results.

The grounding results of one graph and grounding share are those of
scripts/grounding/01_estimate_grounding_shares.py
(src/defgraph/grounding/grounding_io.py): core_nodes.tsv, shares.tsv,
checks.tsv and the snapshot files of every
attempt. Only the last attempt's snapshots are used, since its estimates
are the result.

The comparison writes analyses.tsv, one row per direction and analysis, in
the order they run: the comparison's first direction first (pwn_to_jwn,
pwn_to_wkt, shared_to_all or wkt_to_jwn), and within a direction the
analyses in the order of directions.list_analyses, or of
directions.CELL_RULE_ANALYSES for the analyses.tsv in the CELL_RULES_DIR
folder. Numbers have six decimals; a measure that is not defined is
written "undefined". Columns:

- direction: the source and the target, as directions.DIRECTION_NAMES
  names them: pwn_to_jwn (PWN is the source) or jwn_to_pwn; for the
  English comparisons pwn_to_wkt or wkt_to_pwn, and shared_to_all
  (pwn/shared is the source) or all_to_shared; for the Wiktionary-JWN
  comparison wkt_to_jwn or jwn_to_wkt;
- analysis, band_count: the analysis (main_cells, degrees_held,
  core_only, pos_only or no_cells) and its number of bands;
- cycle_node_count: the cycle nodes the analysis starts from (for
  core_only, those of the source Core);
- source_node_count: those of them it keeps, the ones with a translation
  (for core_only, with one in the target Core);
- cell_count, median_cell_size, small_cell_node_count: the number of
  shuffle cells, their median number of nodes, and the number of nodes in
  cells of at most directions.SMALL_CELL_SIZE nodes;
- coverage_share: the kept nodes' grounding shares over those of all the
  cycle nodes the analysis starts from;
- overlap, shuffle_mean, largest_overlap: the overlap, its mean over all
  shuffles and its largest value over shuffles;
- preservation_index, preservation_index_monte_carlo_error: the index and
  its Monte Carlo error;
- p_value, chance_99th_percentile: from the drawn shuffles;
- overlap_ratio, overlap_ratio_monte_carlo_error: the ratio and its Monte
  Carlo error;
- rank_correlation_in_degree, rank_correlation_out_degree: the
  within-cell rank correlation of the grounding share with the in-degree
  and the out-degree in the source graph: Spearman's correlation inside
  each cell, averaged over the cells with each cell weighted by its number
  of nodes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt

from defgraph.common.file_io import compute_sha256, read_tsv, write_tsv
from defgraph.comparison.directions import AnalysisRow
from defgraph.graph.types import GraphId, Node, get_results_dir, parse_pos
from defgraph.grounding.grounding_io import (
    CHECKS_FILE,
    CHECKS_HEADER,
    CORE_NODES_FILE,
    CORE_NODES_HEADER,
    SHARES_FILE,
    SHARES_HEADER,
)
from defgraph.grounding.grounding_io import STAGE as GROUNDING_STAGE
from defgraph.grounding.runs import CHAIN_COUNT

STAGE = "comparison"
ANALYSES_FILE = "analyses.tsv"
# The folder, inside a comparison's share folder, of the analyses that
# change only the cells (directions.CELL_RULE_ANALYSES).
CELL_RULES_DIR = "cell_rules"
ANALYSES_HEADER = (
    "direction",
    "analysis",
    "band_count",
    "cycle_node_count",
    "source_node_count",
    "cell_count",
    "median_cell_size",
    "small_cell_node_count",
    "coverage_share",
    "overlap",
    "shuffle_mean",
    "largest_overlap",
    "preservation_index",
    "preservation_index_monte_carlo_error",
    "p_value",
    "chance_99th_percentile",
    "overlap_ratio",
    "overlap_ratio_monte_carlo_error",
    "rank_correlation_in_degree",
    "rank_correlation_out_degree",
)
# Snapshot files hold one row of packed bytes per snapshot.
SNAPSHOT_DIMENSIONS = 2
SNAPSHOT_NAME = re.compile(r"core_snapshots_attempt(\d+)_chain(\d+)\.npy")


def get_grounding_dir(results_dir: Path, graph_id: GraphId, share_name: str) -> Path:
    """Return the folder of one graph's grounding share.

    Parameters
    ----------
    results_dir
        The folder that holds the results of every stage.
    graph_id
        The graph.
    share_name
        penalty_<n> or random_order.

    Returns
    -------
    Path
        results_dir/grounding/<graph>/<share_name>.
    """
    return get_results_dir(results_dir, GROUNDING_STAGE, graph_id) / share_name


def read_core_nodes(grounding_dir: Path) -> tuple[Node, ...]:
    """Read core_nodes.tsv: the node of each bit of a snapshot.

    Parameters
    ----------
    grounding_dir
        The folder of one graph's grounding share.

    Returns
    -------
    tuple[Node, ...]
        The Core's nodes in number order.

    Raises
    ------
    ValueError
        If the numbers do not run 0, 1, 2, ... in order.
    """
    nodes: list[Node] = []
    for values in read_tsv(grounding_dir / CORE_NODES_FILE, CORE_NODES_HEADER):
        if values[0] != str(len(nodes)):
            message = (
                f"{grounding_dir / CORE_NODES_FILE}: number {values[0]} is out of order"
            )
            raise ValueError(message)
        nodes.append(Node(values[1], parse_pos(values[2])))
    return tuple(nodes)


def read_shares(grounding_dir: Path) -> dict[Node, float]:
    """Read shares.tsv: the grounding share of every node of every component.

    Parameters
    ----------
    grounding_dir
        The folder of one graph's grounding share.

    Returns
    -------
    dict[Node, float]
        Each node's share as written (six decimals).
    """
    shares = {}
    for values in read_tsv(grounding_dir / SHARES_FILE, SHARES_HEADER):
        shares[Node(values[1], parse_pos(values[2]))] = float(values[3])
    return shares


def find_last_attempt(grounding_dir: Path) -> int:
    """Return the number of the last attempt whose snapshots are saved.

    Parameters
    ----------
    grounding_dir
        The folder of one graph's grounding share.

    Returns
    -------
    int
        The largest attempt number among the snapshot files.

    Raises
    ------
    ValueError
        If the folder holds no snapshot file, or if the last attempt does
        not have exactly the files of chains 0 to CHAIN_COUNT - 1.
    """
    chains_by_attempt: dict[int, set[int]] = {}
    for path in grounding_dir.iterdir():
        match = SNAPSHOT_NAME.fullmatch(path.name)
        if match is not None:
            attempt = int(match.group(1))
            chains_by_attempt.setdefault(attempt, set()).add(int(match.group(2)))
    if not chains_by_attempt:
        message = f"{grounding_dir}: no snapshot file"
        raise ValueError(message)
    last_attempt = max(chains_by_attempt)
    if chains_by_attempt[last_attempt] != set(range(CHAIN_COUNT)):
        message = f"{grounding_dir}: attempt {last_attempt} lacks a chain's snapshots"
        raise ValueError(message)
    return last_attempt


def list_snapshot_paths(grounding_dir: Path, attempt: int) -> list[Path]:
    """Return the snapshot files of one attempt, chain 0 first.

    Parameters
    ----------
    grounding_dir
        The folder of one graph's grounding share.
    attempt
        The attempt number.

    Returns
    -------
    list[Path]
        One path per chain (or group of draws).
    """
    paths = []
    for chain in range(CHAIN_COUNT):
        paths.append(
            grounding_dir / f"core_snapshots_attempt{attempt}_chain{chain}.npy"
        )
    return paths


def read_snapshots(paths: Iterable[Path]) -> list[npt.NDArray[np.uint8]]:
    """Read snapshot files written by grounding_io.write_snapshots.

    Parameters
    ----------
    paths
        The files, in run order.

    Returns
    -------
    list[numpy.ndarray]
        One array of packed rows per file.

    Raises
    ------
    ValueError
        If a file does not hold a two-dimensional array of bytes.
    """
    runs = []
    for path in paths:
        packed = np.load(path, allow_pickle=False)
        if packed.dtype != np.uint8 or packed.ndim != SNAPSHOT_DIMENSIONS:
            message = f"{path}: not rows of packed bits"
            raise ValueError(message)
        runs.append(packed)
    return runs


def read_last_attempt_flags(grounding_dir: Path) -> tuple[int, int]:
    """Read checks.tsv and count the flags of the last attempt.

    Parameters
    ----------
    grounding_dir
        The folder of one graph's grounding share.

    Returns
    -------
    tuple[int, int]
        The number of the last attempt with checks, and how many of its
        checks flagged (0 and 0 for random-order draws, which have no
        check).
    """
    flags_by_attempt: dict[int, int] = {}
    for values in read_tsv(grounding_dir / CHECKS_FILE, CHECKS_HEADER):
        attempt = int(values[0])
        flags_by_attempt.setdefault(attempt, 0)
        if values[5] == "yes":
            flags_by_attempt[attempt] += 1
    if not flags_by_attempt:
        return 0, 0
    last_attempt = max(flags_by_attempt)
    return last_attempt, flags_by_attempt[last_attempt]


def list_grounding_sha256(
    results_dir: Path, grounding_dir: Path, attempt: int
) -> dict[str, str]:
    """List the SHA-256 of the grounding files a comparison reads.

    Parameters
    ----------
    results_dir
        The folder that holds the results of every stage.
    grounding_dir
        The folder of one graph's grounding share.
    attempt
        The attempt whose snapshots are read.

    Returns
    -------
    dict[str, str]
        The path of each file relative to results_dir, with "/", -> its
        SHA-256.
    """
    paths = [
        grounding_dir / CORE_NODES_FILE,
        grounding_dir / SHARES_FILE,
        grounding_dir / CHECKS_FILE,
        *list_snapshot_paths(grounding_dir, attempt),
    ]
    sha256_by_path = {}
    for path in paths:
        relative = path.relative_to(results_dir).as_posix()
        sha256_by_path[relative] = compute_sha256(path)
    return sha256_by_path


def format_value(value: float | None) -> str:
    """Write a number with six decimals, or "undefined" for None.

    Parameters
    ----------
    value
        The number, or None when it is not defined.

    Returns
    -------
    str
        The text written to the file.
    """
    if value is None:
        return "undefined"
    return f"{value:.6f}"


def write_analyses(out_dir: Path, rows: Iterable[AnalysisRow]) -> Path:
    """Write analyses.tsv: every number of every analysis of one comparison and share.

    Parameters
    ----------
    out_dir
        The folder of this comparison and grounding share; it is made if it
        is missing.
    rows
        The analyses, in the order they ran: the first direction of
        DIRECTION_NAMES first, then the analyses in the order of
        directions.list_analyses.

    Returns
    -------
    Path
        The file written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ANALYSES_FILE
    write_tsv(path, ANALYSES_HEADER, _make_analysis_rows(rows))
    return path


def _make_analysis_rows(rows: Iterable[AnalysisRow]) -> Iterator[list[str]]:
    for row in rows:
        yield [
            row.direction,
            row.analysis,
            str(row.band_count),
            str(row.cycle_node_count),
            str(row.source_node_count),
            str(row.cell_count),
            format_value(row.median_cell_size),
            str(row.small_cell_node_count),
            format_value(row.coverage_share),
            format_value(row.measures.overlap),
            format_value(row.measures.shuffle_mean),
            format_value(row.measures.largest_overlap),
            format_value(row.measures.preservation_index),
            format_value(row.errors.preservation_index),
            format_value(row.measures.p_value),
            format_value(row.measures.chance_percentile),
            format_value(row.measures.overlap_ratio),
            format_value(row.errors.overlap_ratio),
            format_value(row.rank_correlation_in_degree),
            format_value(row.rank_correlation_out_degree),
        ]
