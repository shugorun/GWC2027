"""Describe a comparison's contributions by group and its cell sizes.

See docs/comparison.md §8. Reads both graphs of one comparison and their
grounding results for one grounding share, as scripts/comparison/01_compare_languages.py
reads them. For both directions and each analysis (the comparison's own,
directions.list_analyses, then directions.CELL_RULE_ANALYSES), it sums the
contributions of the kept source nodes by group
(cell_descriptions.group_contributions) and describes the sizes of the
cells. No random draw is made. Writes contributions.tsv and
cell_sizes.tsv into <results dir>/comparison/<comparison>/<share>/cells/
(columns in src/defgraph/comparison/cell_descriptions_io.py) and the run
record.

Example (one line):
    uv run python scripts/comparison/08_describe_comparison_cells.py
    --comparison wiktionary_jwn --share penalty_8
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from defgraph.common.run_record import now, start_logging, write_run_record
from defgraph.comparison.analysis import find_point_shares
from defgraph.comparison.cell_descriptions import (
    describe_cell_sizes,
    group_contributions,
    name_components,
)
from defgraph.comparison.cell_descriptions_io import CELLS_DIR, CellsRow, write_cells
from defgraph.comparison.comparison_io import STAGE
from defgraph.comparison.directions import (
    CELL_RULE_ANALYSES,
    COMPARISON_GRAPHS,
    DIRECTION_NAMES,
    PWN_SENSE_GRAPHS,
    TRANSLATION_KINDS,
    Direction,
    list_analyses,
    make_direction,
    prepare_analysis,
)
from defgraph.comparison.language_io import read_language, read_pwn_senses
from defgraph.graph.types import Sense

SHARE_NAMES = ("penalty_8", "penalty_16", "random_order")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--comparison",
        required=True,
        choices=sorted(COMPARISON_GRAPHS),
        help="which pair of graphs to describe",
    )
    parser.add_argument(
        "--share", required=True, choices=SHARE_NAMES, help="which grounding share"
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
    """Read both graphs, describe every direction and analysis, write and log."""
    start_logging()
    started_at = now()
    args = parse_args()
    input_sha256: dict[str, str] = {}
    folders = (args.processed_dir, args.results_dir)
    languages = []
    for graph_id in COMPARISON_GRAPHS[args.comparison]:
        language, _, _ = read_language(folders, graph_id, args.share, input_sha256)
        languages.append(language)
    pwn_senses: tuple[Sense, ...] = ()
    if args.comparison in PWN_SENSE_GRAPHS:
        pwn_senses = read_pwn_senses(
            args.processed_dir, PWN_SENSE_GRAPHS[args.comparison], input_sha256
        )
    analyses = [*list_analyses(args.comparison, args.share), *CELL_RULE_ANALYSES]
    rows = []
    names = DIRECTION_NAMES[args.comparison]
    for name, source, target in (
        (names[0], languages[0], languages[1]),
        (names[1], languages[1], languages[0]),
    ):
        kind = TRANSLATION_KINDS[args.comparison]
        direction = make_direction(name, source, target, kind, pwn_senses)
        rows += describe_direction(direction, analyses)
        logging.info(f"described\t{name}")
    out_dir = args.results_dir / STAGE / args.comparison / args.share / CELLS_DIR
    write_cells(out_dir, rows)
    write_run_record(out_dir, vars(args), started_at, input_sha256)


def describe_direction(
    direction: Direction, analyses: list[tuple[str, int]]
) -> list[CellsRow]:
    """Return the contributions and cell sizes of every analysis of one direction."""
    source_components = name_components(direction.source.graph)
    rows = []
    for kind, band_count in analyses:
        prepared = prepare_analysis(direction, kind, band_count)
        shares = find_point_shares(prepared.source, prepared.target)
        rows.append(
            CellsRow(
                direction=direction.name,
                analysis=kind,
                band_count=band_count,
                grounding_share_total=float(shares[0].sum()),
                groups=group_contributions(
                    direction, kind, prepared, shares, source_components
                ),
                sizes=describe_cell_sizes(prepared.cells, shares[0]),
            )
        )
    return rows


if __name__ == "__main__":
    main()
