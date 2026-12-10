"""Estimate the grounding shares of one graph (docs/grounding.md §1-§3).

Reads one graph (docs/graph_format.md) and finds its strongly connected
components. The grounding shares of every component other than the Core are
computed exactly. The Core's are estimated with 8 Markov chains (two for
each way to start) for the penalized random-order share, or with 8 groups
of independent draws for the random-order share. The four checks of a
chain run are made, and a flagged run is repeated once with doubled burn-in
and snapshots unless --no-repeat is given. Writes, into
<results dir>/grounding/<graph>/<share>/ (penalty_<n> or random_order):
shares.tsv, core_nodes.tsv, sizes.tsv, checks.tsv, the snapshots of every
chain (core_snapshots_attempt<a>_chain<c>.npy) and the run record, which
is deleted first and written last. Once every setting has been checked,
the snapshot files and partial files of an earlier run in that folder are
deleted, and their number is logged.

Example, with the main seed of the paper's runs (one line):
    uv run python scripts/grounding/01_estimate_grounding_shares.py --graph jwn/all/L1
    --size-penalty 8 --seed 326616542
"""

from __future__ import annotations

import argparse
import logging
from fractions import Fraction
from pathlib import Path

from defgraph.common.options import read_count
from defgraph.common.run_record import (
    get_run_record_path,
    now,
    start_logging,
    write_run_record,
)
from defgraph.graph.graph_io import list_file_sha256, read_graph, read_manifest
from defgraph.graph.rules import index_graph
from defgraph.graph.types import (
    IndexedGraph,
    Node,
    get_results_dir,
    parse_graph_path,
)
from defgraph.grounding.chains import ChainSettings
from defgraph.grounding.grounding_io import (
    STAGE,
    clear_old_outputs,
    write_checks,
    write_core_nodes,
    write_shares,
    write_sizes,
    write_snapshots,
)
from defgraph.grounding.runs import (
    Attempt,
    check_batch_settings,
    choose_snapshot_count,
    estimate_core_by_chains,
    estimate_core_by_draws,
    find_exact_component_shares,
    list_share_rows,
)
from defgraph.kernel.components import choose_core, find_components


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--graph", required=True, help="the graph's path, such as jwn/all/L1"
    )
    share = parser.add_mutually_exclusive_group(required=True)
    share.add_argument(
        "--size-penalty", type=read_count, help="the size penalty, such as 8"
    )
    share.add_argument(
        "--random-order", action="store_true", help="estimate the random-order share"
    )
    parser.add_argument("--seed", type=int, required=True, help="the main seed")
    parser.add_argument(
        "--burn-in-sweeps", type=read_count, default=2000, help="default: 2000"
    )
    parser.add_argument(
        "--sweeps-between-snapshots", type=read_count, default=5, help="default: 5"
    )
    parser.add_argument(
        "--snapshots-per-chain",
        type=read_count,
        help="default: 3000 at size penalty 8 and 6000 at 16, as in the paper",
    )
    parser.add_argument(
        "--draw-count",
        type=read_count,
        default=10000,
        help="random-order sets drawn in the Core in all (default: 10000)",
    )
    parser.add_argument(
        "--no-repeat",
        action="store_true",
        help="report flagged checks without repeating the run",
    )
    parser.add_argument(
        "--workers", type=read_count, default=6, help="processes at once (default: 6)"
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
    """Compute, estimate, check, write and log the grounding shares of one graph."""
    start_logging()
    started_at = now()
    args = parse_args()
    graph_id = parse_graph_path(args.graph)
    manifest = read_manifest(args.processed_dir, graph_id)
    components = find_components(read_graph(args.processed_dir, graph_id))
    core = index_graph(choose_core(components))
    size_penalty = None if args.random_order else args.size_penalty
    share_name = "random_order" if args.random_order else f"penalty_{size_penalty}"
    # Every setting and the exact components are checked before the folder
    # is cleared and the chains start, which take about an hour, so that a
    # mistake stops the run at once and deletes nothing. The filled-in
    # snapshots per chain stay in args, so that the run record shows them.
    if size_penalty is None:
        check_batch_settings(None, args.draw_count)
    else:
        given_count = args.snapshots_per_chain
        args.snapshots_per_chain = choose_snapshot_count(size_penalty, given_count)
        check_batch_settings(args.snapshots_per_chain, None)
    settings = make_chain_settings(args, size_penalty)
    exact_shares = find_exact_component_shares(components[1:], size_penalty)

    out_dir = get_results_dir(args.results_dir, STAGE, graph_id) / share_name
    get_run_record_path(out_dir).unlink(missing_ok=True)
    removed_count = clear_old_outputs(out_dir)
    attempts = estimate_core(args, core, settings, share_name)
    share_rows = list_share_rows(components, attempts[-1], exact_shares)
    write_results(out_dir, core, share_rows, attempts)
    write_run_record(out_dir, vars(args), started_at, list_file_sha256(manifest))
    logging.info(f"removed_old_file_count\t{removed_count}")
    log_summary(attempts)


def make_chain_settings(
    args: argparse.Namespace, size_penalty: int | None
) -> ChainSettings | None:
    """Return the settings of the Markov chains, or None for the random-order share."""
    if size_penalty is None:
        return None
    return ChainSettings(
        size_penalty,
        args.burn_in_sweeps,
        args.sweeps_between_snapshots,
        args.snapshots_per_chain,
    )


def estimate_core(
    args: argparse.Namespace,
    core: IndexedGraph,
    settings: ChainSettings | None,
    share_name: str,
) -> list[Attempt]:
    """Estimate the Core's shares by Markov chains, or by draws for random order."""
    seed_base = (args.seed, args.graph, share_name)
    if settings is None:
        return [estimate_core_by_draws(core, args.draw_count, seed_base, args.workers)]
    may_repeat = not args.no_repeat
    return estimate_core_by_chains(
        core, settings, seed_base, args.workers, may_repeat=may_repeat
    )


def write_results(
    out_dir: Path,
    core: IndexedGraph,
    share_rows: list[tuple[int, Node, float | Fraction, float]],
    attempts: list[Attempt],
) -> None:
    """Write the shares, the Core's nodes, every snapshot, the sizes and the checks."""
    write_shares(out_dir, share_rows)
    write_core_nodes(out_dir, core)
    for attempt in attempts:
        for chain, run in enumerate(attempt.runs):
            write_snapshots(out_dir, attempt.attempt, chain, run.snapshots)
    write_sizes(out_dir, attempts)
    write_checks(out_dir, attempts)


def log_summary(attempts: list[Attempt]) -> None:
    """Log the attempts, the flags and the mean set size, one name and value a line."""
    final = attempts[-1]
    flags = 0
    for attempt in attempts:
        for result in attempt.checks:
            if result.is_flagged:
                flags += 1
    sizes = 0
    snapshot_count = 0
    for run in final.runs:
        sizes += int(run.sizes_after_pruning.sum())
        snapshot_count += len(run.sizes_after_pruning)
    logging.info(f"attempt_count\t{len(attempts)}")
    logging.info(f"flagged_check_count\t{flags}")
    logging.info(f"mean_set_size\t{sizes / snapshot_count:.2f}")


if __name__ == "__main__":
    main()
