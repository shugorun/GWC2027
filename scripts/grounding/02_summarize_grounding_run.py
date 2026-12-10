"""Summarize one grounding run: its set sizes, checks and Monte Carlo errors.

Reads sizes.tsv, checks.tsv and shares.tsv of one graph and grounding
share, as scripts/grounding/01_estimate_grounding_shares.py wrote them, and summarizes
the last attempt (src/defgraph/grounding/summary.py): the number of
chains and sets, the Core's mean set size, the mean size of the grounding
sets of the whole graph and the part of it outside the Core, the median
and largest Monte Carlo error of the Core nodes, and, for a run of Markov
chains, the largest drift, the between-start ratio, the largest far-chain
ratio and the number of flagged checks. Writes
<results dir>/grounding_summary/<graph>/<share>/summary.tsv (columns in
src/defgraph/grounding/summary_io.py) and the run record.

Example (one line):
    uv run python scripts/grounding/02_summarize_grounding_run.py --graph jwn/all/L1
    --share penalty_8
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from defgraph.common.file_io import compute_sha256
from defgraph.common.run_record import now, start_logging, write_run_record
from defgraph.graph.types import get_results_dir, parse_graph_path
from defgraph.grounding.grounding_io import STAGE as GROUNDING_STAGE
from defgraph.grounding.summary import summarize_run
from defgraph.grounding.summary_io import (
    RUN_FILES,
    STAGE,
    read_checks,
    read_share_rows,
    read_sizes,
    write_summary,
)

SHARE_NAMES = ("penalty_8", "penalty_16", "random_order")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--graph", required=True, help="the graph's path, such as jwn/all/L1"
    )
    parser.add_argument(
        "--share", required=True, choices=SHARE_NAMES, help="which grounding share"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("data/results"),
        help="the folder that holds the results of every stage (default: data/results)",
    )
    return parser.parse_args()


def main() -> None:
    """Read one run's files, summarize them, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    graph_id = parse_graph_path(args.graph)
    run_dir = get_results_dir(args.results_dir, GROUNDING_STAGE, graph_id) / args.share
    input_sha256 = {}
    for file_name in RUN_FILES:
        path = run_dir / file_name
        relative_path = path.relative_to(args.results_dir).as_posix()
        input_sha256[relative_path] = compute_sha256(path)
    summary = summarize_run(
        read_sizes(run_dir), read_checks(run_dir), read_share_rows(run_dir)
    )
    out_dir = get_results_dir(args.results_dir, STAGE, graph_id) / args.share
    write_summary(out_dir, summary)
    write_run_record(out_dir, vars(args), started_at, input_sha256)
    logging.info(f"set_count\t{summary.set_count}")
    logging.info(f"whole_graph_mean_set_size\t{summary.whole_graph_mean_set_size:.6f}")
    logging.info(f"flagged_check_count\t{summary.flagged_check_count}")


if __name__ == "__main__":
    main()
