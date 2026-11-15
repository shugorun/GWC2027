"""Write the files of the Kernel and the components (docs/kernel_and_core.md §5).

The later stages never read these files: they compute the Kernel and the
components again from the graph. The files are for the reports and for
people to read.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path

from defgraph.common.file_io import write_tsv
from defgraph.graph.types import DefinitionGraph
from defgraph.kernel.sizes import GraphSizes

STAGE = "kernel_and_core"
KERNEL_NODES_FILE = "kernel_nodes.tsv"
COMPONENTS_FILE = "components.tsv"
SIZES_FILE = "sizes.tsv"
KERNEL_NODES_HEADER = ("lemma", "pos")
COMPONENTS_HEADER = ("component", "lemma", "pos")
SIZES_HEADER = ("name", "value")


def write_kernel_nodes(out_dir: Path, kernel: DefinitionGraph) -> Path:
    """Write kernel_nodes.tsv: one row per node of the Kernel.

    Parameters
    ----------
    out_dir
        The results folder of the graph. It is made if it is missing.
    kernel
        The Kernel.

    Returns
    -------
    Path
        The file written. Its columns are lemma and pos, and its rows are
        in the order of nodes.tsv: by pos, then lemma.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / KERNEL_NODES_FILE
    write_tsv(path, KERNEL_NODES_HEADER, _make_kernel_node_rows(kernel))
    return path


def _make_kernel_node_rows(kernel: DefinitionGraph) -> Iterator[list[str]]:
    for node in kernel.nodes:
        yield [node.lemma, node.pos]


def write_components(out_dir: Path, components: tuple[DefinitionGraph, ...]) -> Path:
    """Write components.tsv: one row per node of a component with a cycle.

    Parameters
    ----------
    out_dir
        The results folder of the graph. It is made if it is missing.
    components
        The components with a cycle, numbered as find_components() gives
        them.

    Returns
    -------
    Path
        The file written. Its columns are component (the component's
        number, 0 for the Core), lemma and pos, and its rows are sorted by
        component, then pos, then lemma.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / COMPONENTS_FILE
    write_tsv(path, COMPONENTS_HEADER, _make_component_rows(components))
    return path


def _make_component_rows(
    components: tuple[DefinitionGraph, ...],
) -> Iterator[list[str]]:
    for component_number, component in enumerate(components):
        for node in component.nodes:
            yield [str(component_number), node.lemma, node.pos]


def list_sizes(sizes: GraphSizes) -> list[tuple[str, int]]:
    """Return the sizes of a graph as (name, value), in the order of GraphSizes.

    Parameters
    ----------
    sizes
        The sizes.

    Returns
    -------
    list[tuple[str, int]]
        One pair per field of GraphSizes.
    """
    named_sizes = []
    for field in fields(sizes):
        named_sizes.append((field.name, getattr(sizes, field.name)))
    return named_sizes


def write_sizes(out_dir: Path, sizes: GraphSizes) -> Path:
    """Write sizes.tsv: one row per size of the graph.

    Parameters
    ----------
    out_dir
        The results folder of the graph. It is made if it is missing.
    sizes
        The sizes of the graph, its Kernel and its components.

    Returns
    -------
    Path
        The file written. Its columns are name and value, and its rows are
        in the order of the fields of sizes.GraphSizes.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SIZES_FILE
    rows = []
    for name, value in list_sizes(sizes):
        rows.append([name, str(value)])
    write_tsv(path, SIZES_HEADER, rows)
    return path
