"""Find the Kernel, the components with a cycle and the Core of one graph.

Reads one graph and its senses from the processed folder
(docs/graph_format.md), checks each answer with defgraph.kernel.checks,
and writes kernel_nodes.tsv, components.tsv, sizes.tsv (the counts of
defgraph.kernel.sizes.GraphSizes) and the run record into
<results dir>/kernel_and_core/<graph>/ (docs/kernel_and_core.md §5).
The run record is deleted first and written last.

Example:
    uv run python scripts/graphs/04_find_kernel_and_core.py --graph jwn/all/L1
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from defgraph.common.run_record import (
    get_run_record_path,
    now,
    start_logging,
    write_run_record,
)
from defgraph.graph.graph_io import (
    list_file_sha256,
    read_graph,
    read_manifest,
    read_senses,
)
from defgraph.graph.types import (
    format_graph_path,
    get_results_dir,
    parse_graph_path,
)
from defgraph.kernel.checks import check_components, check_kernel
from defgraph.kernel.components import find_components
from defgraph.kernel.kernel import find_kernel
from defgraph.kernel.kernel_io import (
    STAGE,
    list_sizes,
    write_components,
    write_kernel_nodes,
    write_sizes,
)
from defgraph.kernel.sizes import count_graph_sizes


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--graph", required=True, help="the graph's path, such as jwn/all/L1"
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
    """Find, check, write and log the Kernel and the components of one graph."""
    start_logging()
    started_at = now()
    args = parse_args()
    graph_id = parse_graph_path(args.graph)
    manifest = read_manifest(args.processed_dir, graph_id)
    graph = read_graph(args.processed_dir, graph_id)
    senses = read_senses(args.processed_dir, graph_id)

    kernel = find_kernel(graph)
    check_kernel(graph, kernel)
    components = find_components(graph)
    check_components(graph, components)
    # count_graph_sizes picks the Core, and stops if no single component is
    # the largest.
    sizes = count_graph_sizes(graph, senses, kernel, components)

    out_dir = get_results_dir(args.results_dir, STAGE, graph_id)
    get_run_record_path(out_dir).unlink(missing_ok=True)
    write_kernel_nodes(out_dir, kernel)
    write_components(out_dir, components)
    write_sizes(out_dir, sizes)
    write_run_record(out_dir, vars(args), started_at, list_file_sha256(manifest))

    logging.info(f"graph\t{format_graph_path(graph_id)}")
    for name, value in list_sizes(sizes):
        logging.info(f"{name}\t{value}")


if __name__ == "__main__":
    main()
