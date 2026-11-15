"""Records of every sampled subgraph and node, and their summaries.

Nothing here reads or writes a file. For each kept subgraph and each kind
of grounding share, the share is compared with the minimum-set share
(agreement.py). Each size range is summarized over all its subgraphs, and
again over those with two or more minimum grounding sets, where the
minimum-set share is not just 0 or 1. For every node, the difference
between its share and its minimum-set share is grouped by its out-degree
inside its subgraph (1, 2, or 3 or more), its part of speech, and whether
it lies in a mutual pair inside its subgraph. The out-degree is counted
inside the subgraph because the shares are computed on the subgraph.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, Node
from defgraph.validation.agreement import (
    RangeSummary,
    SubgraphAgreement,
    find_group_means,
    measure_subgraph,
    summarize_size_range,
)
from defgraph.validation.minimum_sets import find_minimum_set_shares
from defgraph.validation.sampled_subgraphs import make_subgraph
from defgraph.validation.subgraph_runs import SampledSubgraph
from defgraph.validation.subgraph_shares import SHARE_KINDS, SubgraphShares

ALL_SUBGRAPHS = "all"
SEVERAL_MINIMUM_SETS = "several_minimum_sets"
# Subgraphs with this many minimum sets or more are summarized again, since
# with one set the minimum-set share is only 0 or 1.
SEVERAL_SET_COUNT = 2
# Out-degrees inside a subgraph are grouped as 1, 2, and this or more: every
# node of a strongly connected subgraph has at least one edge out.
LARGEST_OUT_DEGREE_GROUP = 3


@dataclass(frozen=True, slots=True)
class NodeRecord:
    """One node of one kept subgraph, with its shares.

    out_degree_in_subgraph counts its edges out inside the subgraph;
    is_in_mutual_pair is True when some node of the subgraph and it define
    each other; shares maps each kind of grounding share to its share.
    """

    size_range: str
    number: int
    node: Node
    out_degree_in_subgraph: int
    is_in_mutual_pair: bool
    minimum_set_share: float
    shares: dict[str, float]


@dataclass(frozen=True, slots=True)
class SubgraphRecord:
    """One kept subgraph, its minimum sets and each kind's agreement."""

    size_range: str
    number: int
    node_count: int
    edge_count: int
    minimum_set_count: int
    minimum_size: int
    agreements: dict[str, SubgraphAgreement]


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """The summary of one size range, kind of share and subset of subgraphs."""

    size_range: str
    kind: str
    subset: str
    summary: RangeSummary


@dataclass(frozen=True, slots=True)
class GroupRow:
    """The mean difference of one group of nodes in one size range and kind."""

    size_range: str
    kind: str
    grouping: str
    group: str
    node_count: int
    mean_difference: float


def record_subgraph(
    core: DefinitionGraph, subgraph: SampledSubgraph, shares: SubgraphShares
) -> tuple[SubgraphRecord, list[NodeRecord]]:
    """Record one kept subgraph and each of its nodes.

    Parameters
    ----------
    core
        The Core the subgraph was drawn from.
    subgraph
        The kept subgraph.
    shares
        Its grounding shares of every kind, in its node order.

    Returns
    -------
    tuple[SubgraphRecord, list[NodeRecord]]
        The subgraph's record, and one record per node in its node order.
    """
    graph = make_subgraph(core, subgraph.node_numbers)
    indexed = index_graph(graph)
    node_count = len(indexed.nodes)
    minimum_set_shares = find_minimum_set_shares(node_count, subgraph.minimum_sets)
    minimum_size = subgraph.minimum_sets[0].bit_count()
    agreements = {}
    for kind in SHARE_KINDS:
        agreements[kind] = measure_subgraph(
            shares.shares[kind],
            minimum_set_shares,
            shares.mean_sizes[kind],
            minimum_size,
        )
    record = SubgraphRecord(
        size_range=subgraph.size_range,
        number=subgraph.number,
        node_count=node_count,
        edge_count=len(graph.edges),
        minimum_set_count=len(subgraph.minimum_sets),
        minimum_size=minimum_size,
        agreements=agreements,
    )
    node_records = []
    for number, node in enumerate(indexed.nodes):
        node_shares = {}
        for kind in SHARE_KINDS:
            node_shares[kind] = shares.shares[kind][number]
        node_records.append(
            NodeRecord(
                size_range=subgraph.size_range,
                number=subgraph.number,
                node=node,
                out_degree_in_subgraph=len(indexed.out_neighbors[number]),
                is_in_mutual_pair=has_mutual_pair(indexed.out_neighbors, number),
                minimum_set_share=minimum_set_shares[number],
                shares=node_shares,
            )
        )
    return record, node_records


def has_mutual_pair(out_neighbors: tuple[tuple[int, ...], ...], node: int) -> bool:
    """Tell whether node and one of the nodes it defines define each other.

    Parameters
    ----------
    out_neighbors
        For each node, the nodes it is used to define.
    node
        The node's number.

    Returns
    -------
    bool
        True when an edge goes back from one of its targets to it.
    """
    return any(node in out_neighbors[target] for target in out_neighbors[node])


def name_out_degree_group(out_degree: int) -> str:
    """Return the group of an out-degree: "1", "2", or "3_or_more".

    Parameters
    ----------
    out_degree
        A node's out-degree inside its subgraph, at least 1.

    Returns
    -------
    str
        The group's name.

    Raises
    ------
    ValueError
        If the out-degree is below 1, which a strongly connected subgraph
        cannot have.
    """
    if out_degree < 1:
        message = f"an out-degree of {out_degree} in a strongly connected subgraph"
        raise ValueError(message)
    if out_degree >= LARGEST_OUT_DEGREE_GROUP:
        return f"{LARGEST_OUT_DEGREE_GROUP}_or_more"
    return str(out_degree)


def summarize_subgraphs(
    records: Sequence[SubgraphRecord], size_ranges: Sequence[str]
) -> list[SummaryRow]:
    """Summarize each size range, kind, and subset of subgraphs.

    Parameters
    ----------
    records
        Every kept subgraph's record.
    size_ranges
        The size ranges, in the order to report them.

    Returns
    -------
    list[SummaryRow]
        By size range, then kind (SHARE_KINDS), then subset: all
        subgraphs, and those with SEVERAL_SET_COUNT or more minimum sets
        when there are any.
    """
    rows = []
    for size_range in size_ranges:
        range_records = []
        for record in records:
            if record.size_range == size_range:
                range_records.append(record)
        for kind in SHARE_KINDS:
            rows.extend(_summarize_kind(size_range, kind, range_records))
    return rows


def _summarize_kind(
    size_range: str, kind: str, range_records: list[SubgraphRecord]
) -> list[SummaryRow]:
    """Summarize one size range and kind: all subgraphs, then with several sets."""
    every = []
    several = []
    for record in range_records:
        every.append(record.agreements[kind])
        if record.minimum_set_count >= SEVERAL_SET_COUNT:
            several.append(record.agreements[kind])
    rows = [SummaryRow(size_range, kind, ALL_SUBGRAPHS, summarize_size_range(every))]
    if several:
        rows.append(
            SummaryRow(
                size_range, kind, SEVERAL_MINIMUM_SETS, summarize_size_range(several)
            )
        )
    return rows


def group_differences(
    node_records: Sequence[NodeRecord], size_ranges: Sequence[str]
) -> list[GroupRow]:
    """Return the mean difference from the minimum-set share by group of nodes.

    Parameters
    ----------
    node_records
        Every node of every kept subgraph.
    size_ranges
        The size ranges, in the order to report them.

    Returns
    -------
    list[GroupRow]
        By size range, kind, grouping (out_degree_in_subgraph,
        part_of_speech, mutual_pair), then group in sorted order.
    """
    rows = []
    for size_range in size_ranges:
        range_nodes = []
        for record in node_records:
            if record.size_range == size_range:
                range_nodes.append(record)
        if range_nodes:
            rows.extend(_group_size_range(size_range, range_nodes))
    return rows


def _group_size_range(size_range: str, range_nodes: list[NodeRecord]) -> list[GroupRow]:
    """Group the nodes of one size range in each of the three ways, for every kind."""
    groupings: dict[str, list[str]] = {
        "out_degree_in_subgraph": [],
        "part_of_speech": [],
        "mutual_pair": [],
    }
    for record in range_nodes:
        out_degree_group = name_out_degree_group(record.out_degree_in_subgraph)
        groupings["out_degree_in_subgraph"].append(out_degree_group)
        groupings["part_of_speech"].append(record.node.pos)
        groupings["mutual_pair"].append("yes" if record.is_in_mutual_pair else "no")
    rows = []
    for kind in SHARE_KINDS:
        differences = []
        for record in range_nodes:
            differences.append(record.shares[kind] - record.minimum_set_share)
        for grouping, groups in groupings.items():
            for group, (count, mean) in find_group_means(groups, differences).items():
                rows.append(GroupRow(size_range, kind, grouping, group, count, mean))
    return rows
