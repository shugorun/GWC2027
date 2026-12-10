"""Compare the grounding shares with the minimum-set share on sampled subgraphs.

Reads one graph and draws sampled subgraphs of its Core, one language at a
time (src/defgraph/validation): small ones of 6 to 16 nodes, whose
penalized random-order shares (size penalties 8 and 16), random-order
share and minimum grounding sets are all exact, and larger ones of 20 to
60 nodes, whose minimum sets CP-SAT lists and whose shares come from
Markov chains and draws. Every seed is derived from the main seed and the
role of its generator. Writes, into <results dir>/validation/<graph>/,
subgraphs.tsv, nodes.tsv, summary.tsv, groups.tsv and draws.tsv (columns
in validation_io.py) and the run record.

Example, with the main seed of the paper's runs (one line):
    uv run python scripts/grounding/03_validate_grounding_shares.py --graph jwn/all/L1
    --seed 326616542
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from defgraph.common.options import read_count
from defgraph.common.run_record import (
    get_run_record_path,
    now,
    start_logging,
    write_run_record,
)
from defgraph.graph.graph_io import list_file_sha256, read_graph, read_manifest
from defgraph.graph.types import DefinitionGraph, format_graph_path, parse_graph_path
from defgraph.grounding.seeds import derive_seed
from defgraph.kernel.components import choose_core, find_components
from defgraph.validation.measures import (
    NodeRecord,
    SubgraphRecord,
    group_differences,
    record_subgraph,
    summarize_subgraphs,
)
from defgraph.validation.subgraph_runs import (
    MID_SIZE_RANGES,
    SMALL_SIZE_RANGES,
    DrawCounts,
    DrawPlan,
    SampledSubgraph,
    draw_subgraphs,
    find_all_shares,
    name_size_range,
)
from defgraph.validation.subgraph_shares import SUBGRAPH_ESTIMATE_SETTINGS
from defgraph.validation.validation_io import (
    STAGE,
    write_draws,
    write_groups,
    write_nodes,
    write_subgraphs,
    write_summary,
)


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--graph", required=True, help="the graph's path, such as jwn/all/L1"
    )
    parser.add_argument("--seed", type=int, required=True, help="the main seed")
    parser.add_argument(
        "--small-per-range",
        type=read_count,
        default=100,
        help="subgraphs kept in each size range of 6 to 16 nodes (default: 100)",
    )
    parser.add_argument(
        "--mid-per-range",
        type=read_count,
        default=50,
        help="subgraphs kept in each size range of 20 to 60 nodes (default: 50)",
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
    """Draw, list, compute, compare, write and log, for one graph."""
    start_logging()
    started_at = now()
    args = parse_args()
    graph_id = parse_graph_path(args.graph)
    manifest = read_manifest(args.processed_dir, graph_id)
    core = choose_core(find_components(read_graph(args.processed_dir, graph_id)))
    out_dir = args.results_dir / STAGE / format_graph_path(graph_id)
    get_run_record_path(out_dir).unlink(missing_ok=True)
    kept, draw_counts = draw_both(core, args)
    size_ranges = []
    for size_range in (*SMALL_SIZE_RANGES, *MID_SIZE_RANGES):
        size_ranges.append(name_size_range(size_range))
    # Kept in drawing order, the size ranges are mixed; the files list them by
    # size range and then number.
    kept.sort(
        key=lambda subgraph: (size_ranges.index(subgraph.size_range), subgraph.number)
    )
    shares = find_all_shares(
        core, kept, args.seed, args.workers, SUBGRAPH_ESTIMATE_SETTINGS
    )
    records: list[SubgraphRecord] = []
    node_records: list[NodeRecord] = []
    for subgraph, subgraph_shares in zip(kept, shares, strict=True):
        record, nodes = record_subgraph(core, subgraph, subgraph_shares)
        records.append(record)
        node_records.extend(nodes)
    write_subgraphs(out_dir, records)
    write_nodes(out_dir, node_records)
    write_summary(out_dir, summarize_subgraphs(records, size_ranges))
    write_groups(out_dir, group_differences(node_records, size_ranges))
    write_draws(out_dir, draw_counts)
    write_run_record(out_dir, vars(args), started_at, list_file_sha256(manifest))
    log_draws(draw_counts)


def draw_both(
    core: DefinitionGraph, args: argparse.Namespace
) -> tuple[list[SampledSubgraph], list[tuple[str, DrawCounts]]]:
    """Draw the small subgraphs, then the larger ones, each from its own generator."""
    graph_path = format_graph_path(core.graph_id)
    plans = (
        ("small", DrawPlan(SMALL_SIZE_RANGES, args.small_per_range, is_exact=True)),
        ("mid", DrawPlan(MID_SIZE_RANGES, args.mid_per_range, is_exact=False)),
    )
    kept: list[SampledSubgraph] = []
    draw_counts = []
    for draw, plan in plans:
        role = ("validation", graph_path, draw, "draw")
        generator = random.Random(derive_seed(args.seed, role))
        draw_kept, counts = draw_subgraphs(core, plan, generator)
        kept.extend(draw_kept)
        draw_counts.append((draw, counts))
    return kept, draw_counts


def log_draws(draw_counts: list[tuple[str, DrawCounts]]) -> None:
    """Log what became of the subgraphs each draw grew."""
    for draw, counts in draw_counts:
        skipped = sum(counts.skipped.values())
        logging.info(
            f"{draw}\tgrown\t{counts.grown}\tkept\t{counts.kept}"
            f"\tduplicates\t{counts.duplicates}\tskipped\t{skipped}"
        )


if __name__ == "__main__":
    main()
