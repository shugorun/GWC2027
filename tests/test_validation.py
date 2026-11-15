"""Tests for src/defgraph/validation: subgraphs, minimum sets, shares, agreement.

Expected values come from hand calculations in the comments, from brute
force (every set of nodes tried, tests/brute_force.py), and from the exact
star values of tests/test_grounding_exact.py.
"""

import random

import pytest
from ortools.sat.python import cp_model

from brute_force import find_grounding_node_sets
from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node
from defgraph.kernel.components import find_components
from defgraph.validation import minimum_sets
from defgraph.validation.agreement import (
    SubgraphAgreement,
    find_correlation,
    find_group_means,
    find_mean_absolute_difference,
    measure_subgraph,
    summarize_size_range,
)
from defgraph.validation.measures import (
    NodeRecord,
    SubgraphRecord,
    group_differences,
    has_mutual_pair,
    name_out_degree_group,
    record_subgraph,
    summarize_subgraphs,
)
from defgraph.validation.minimum_sets import (
    LISTED,
    TOO_MANY,
    UNSOLVED,
    find_minimum_set_shares,
    list_minimum_sets_exactly,
    list_minimum_sets_with_cp_sat,
)
from defgraph.validation.sampled_subgraphs import (
    find_path_back,
    find_size_range,
    grow_subgraph_nodes,
    make_subgraph,
)
from defgraph.validation.subgraph_runs import (
    DrawPlan,
    SampledSubgraph,
    draw_subgraphs,
    find_all_shares,
)
from defgraph.validation.subgraph_shares import (
    SUBGRAPH_ESTIMATE_SETTINGS,
    EstimateSettings,
    SubgraphShares,
    estimate_subgraph_shares,
    find_exact_subgraph_shares,
)
from random_graphs import make_random_graph

GRAPH_ID = GraphId("jwn", "all", "L1")


def make_graph(lemmas, pairs):
    """Make a graph of nouns from (source, target) lemma pairs."""
    nodes = tuple(Node(lemma, "n") for lemma in lemmas)
    by_lemma = {node.lemma: node for node in nodes}
    edges = []
    for source, target in sorted(pairs):
        edges.append(Edge(by_lemma[source], by_lemma[target]))
    return DefinitionGraph(GRAPH_ID, nodes, tuple(edges))


def make_star():
    """Make a center c and leaves l1, l2, each a mutual pair with the center."""
    pairs = [("c", "l1"), ("l1", "c"), ("c", "l2"), ("l2", "c")]
    return make_graph(["c", "l1", "l2"], pairs)


def small_cores():
    """Return the largest component of small random graphs, 5 to 9 nodes."""
    cores = []
    for seed in range(10):
        components = find_components(make_random_graph(seed, 9, 22))
        if components and len(components[0].nodes) >= 5:
            cores.append(components[0])
    return cores


def to_bits(graph, node_set):
    """Return a set of nodes as the bits of the graph's node order."""
    bits = 0
    for number, node in enumerate(graph.nodes):
        if node in node_set:
            bits |= 1 << number
    return bits


# --- sampled subgraphs -------------------------------------------------------


def test_the_path_back_is_found_within_its_steps_only():
    # a -> b -> c -> a: from a back to {a} takes three steps (a, b, c).
    triangle = index_graph(
        make_graph(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    )
    assert find_path_back(triangle, 0, {0}, 3) == [0, 1, 2]
    assert find_path_back(triangle, 0, {0}, 2) is None
    # From b back into {a}: b, c.
    assert find_path_back(triangle, 1, {0}, 4) == [1, 2]


def test_grown_subgraphs_are_strongly_connected_and_within_size():
    core = find_components(make_random_graph(1, 60, 240))[0]
    indexed = index_graph(core)
    generator = random.Random(2)
    for _ in range(30):
        node_numbers = grow_subgraph_nodes(indexed, 12, 16, generator)
        if node_numbers is None:
            continue
        assert len(node_numbers) <= 16
        assert node_numbers == sorted(node_numbers)
        make_subgraph(core, node_numbers)


def test_a_subgraph_that_is_not_strongly_connected_is_refused():
    graph = make_graph(["a", "b", "c"], [("a", "b"), ("b", "a"), ("b", "c")])
    with pytest.raises(ValueError, match="not strongly connected"):
        make_subgraph(graph, [0, 1, 2])
    assert len(make_subgraph(graph, [0, 1]).edges) == 2


def test_size_ranges():
    size_ranges = ((6, 9), (10, 12))
    assert find_size_range(6, size_ranges) == 0
    assert find_size_range(12, size_ranges) == 1
    assert find_size_range(5, size_ranges) is None
    assert find_size_range(13, size_ranges) is None


# --- minimum grounding sets ----------------------------------------------------


def test_minimum_sets_match_brute_force():
    for core in small_cores():
        grounding_sets = find_grounding_node_sets(core)
        smallest = min(len(node_set) for node_set in grounding_sets)
        expected = set()
        for node_set in grounding_sets:
            if len(node_set) == smallest:
                expected.add(to_bits(core, node_set))
        indexed = index_graph(core)
        exact = list_minimum_sets_exactly(indexed)
        assert exact.status == LISTED
        assert set(exact.sets) == expected
        assert list_minimum_sets_with_cp_sat(indexed).sets == exact.sets


def test_cp_sat_reports_too_many_sets_and_running_out_of_time(monkeypatch):
    # The triangle has three minimum sets, {a}, {b} and {c}.
    triangle = index_graph(
        make_graph(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    )
    assert list_minimum_sets_with_cp_sat(triangle).sets == (1, 2, 4)
    monkeypatch.setattr(minimum_sets, "MAX_LISTED_SETS", 2)
    assert list_minimum_sets_with_cp_sat(triangle).status == TOO_MANY
    monkeypatch.setattr(minimum_sets, "MAX_LISTED_SETS", 3)
    assert list_minimum_sets_with_cp_sat(triangle).status == LISTED
    core = index_graph(find_components(make_random_graph(3, 40, 120))[0])
    monkeypatch.setattr(minimum_sets, "DETERMINISTIC_TIME_LIMIT", 0.0)
    assert list_minimum_sets_with_cp_sat(core) == minimum_sets.MinimumSetListing(
        UNSOLVED, ()
    )


def test_minimum_set_shares_by_hand():
    # Sets {0, 2} and {1, 2}: node 0 in one of two, node 1 in one, node 2 in both.
    assert find_minimum_set_shares(3, (0b101, 0b110)) == [0.5, 0.5, 1.0]


# --- shares on a subgraph ------------------------------------------------------


def test_exact_shares_of_the_star():
    # Leaf share at penalty 8 with 2 leaves: (8 + 1/3) / (8 + 9^2) = 25/267;
    # the set is both leaves with that probability and the center otherwise,
    # so the mean set size is 1 + 25/267. Random order: the set is the two
    # leaves only when the center comes first, 1/3.
    shares = find_exact_subgraph_shares(index_graph(make_star()))
    assert shares.shares["penalty_8"][1] == pytest.approx(25 / 267, abs=1e-12)
    assert shares.mean_sizes["penalty_8"] == pytest.approx(1 + 25 / 267, abs=1e-12)
    assert shares.shares["random_order"][1] == pytest.approx(1 / 3, abs=1e-12)
    assert shares.mean_sizes["random_order"] == pytest.approx(4 / 3, abs=1e-12)


def test_estimated_shares_of_the_star_are_close_to_the_exact_ones():
    # 20,000 snapshots: a share's error is far below 0.02.
    indexed = index_graph(make_star())
    exact = find_exact_subgraph_shares(indexed)
    estimated = estimate_subgraph_shares(
        indexed, 7, ("test", 0), SUBGRAPH_ESTIMATE_SETTINGS
    )
    for kind in exact.shares:
        for exact_share, estimated_share in zip(
            exact.shares[kind], estimated.shares[kind], strict=True
        ):
            assert estimated_share == pytest.approx(exact_share, abs=0.02)


# --- agreement -------------------------------------------------------------------


def test_correlation_and_difference_by_hand():
    # (1, 2, 3) against (2, 4, 6): correlation 1; against (3, 2, 1): -1.
    assert find_correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(
        1.0, abs=1e-12
    )
    assert find_correlation([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(
        -1.0, abs=1e-12
    )
    assert find_correlation([1.0, 1.0], [0.0, 1.0]) is None
    # |0.5 - 0.25| and |0 - 0.5| average to 0.375.
    assert find_mean_absolute_difference([0.5, 0.0], [0.25, 0.5]) == pytest.approx(
        0.375, abs=1e-12
    )
    agreement = measure_subgraph([0.5, 0.0], [0.25, 0.5], 3.0, 2)
    assert agreement.size_ratio == pytest.approx(1.5, abs=1e-12)


def test_size_range_summary_by_hand():
    # Correlations 0.9, 0.5, 0.7 and one undefined: median 0.7; the 10th
    # percentile with linear interpolation is 0.5 + 0.2 * (0.7 - 0.5) = 0.54.
    agreements = [
        SubgraphAgreement(0.9, 0.1, 1.0),
        SubgraphAgreement(0.5, 0.3, 1.2),
        SubgraphAgreement(0.7, 0.2, 1.1),
        SubgraphAgreement(None, 0.0, 1.0),
    ]
    summary = summarize_size_range(agreements)
    assert (summary.subgraph_count, summary.undefined_correlation_count) == (4, 1)
    assert summary.median_correlation == pytest.approx(0.7, abs=1e-12)
    assert summary.tenth_percentile_correlation == pytest.approx(0.54, abs=1e-12)
    assert summary.mean_absolute_difference == pytest.approx(0.15, abs=1e-12)
    assert summary.mean_size_ratio == pytest.approx(1.075, abs=1e-12)
    none_defined = summarize_size_range([SubgraphAgreement(None, 0.0, 1.0)])
    assert none_defined.median_correlation is None
    with pytest.raises(ValueError, match="no subgraph"):
        summarize_size_range([])


def test_group_means_by_hand():
    means = find_group_means(["v", "n", "n"], [0.3, 0.1, -0.1])
    assert list(means) == ["n", "v"]
    assert means["n"][0] == 2
    assert means["n"][1] == pytest.approx(0.0, abs=1e-12)
    assert means["v"] == (1, pytest.approx(0.3, abs=1e-12))


# --- records ---------------------------------------------------------------------


def test_a_subgraph_record_by_hand():
    # The star as its own Core: minimum sets {c} only (bits 0b001), so the
    # minimum-set shares are 1, 0, 0 and the minimum size is 1. Every node
    # lies in a mutual pair; the center has out-degree 2, a leaf 1.
    star = make_star()
    subgraph = SampledSubgraph("x", 0, (0, 1, 2), (0b001,), is_exact=True)
    shares = SubgraphShares(
        shares={
            kind: [0.9, 0.1, 0.1]
            for kind in ("penalty_8", "penalty_16", "random_order")
        },
        mean_sizes=dict.fromkeys(("penalty_8", "penalty_16", "random_order"), 1.2),
    )
    record, nodes = record_subgraph(star, subgraph, shares)
    assert (record.node_count, record.edge_count) == (3, 4)
    assert (record.minimum_set_count, record.minimum_size) == (1, 1)
    assert record.agreements["penalty_8"].size_ratio == pytest.approx(1.2, abs=1e-12)
    assert [node.out_degree_in_subgraph for node in nodes] == [2, 1, 1]
    assert all(node.is_in_mutual_pair for node in nodes)
    assert [node.minimum_set_share for node in nodes] == [1.0, 0.0, 0.0]
    assert nodes[1].shares["penalty_16"] == pytest.approx(0.1, abs=1e-12)


# --- drawing ---------------------------------------------------------------------


def count_outcomes(counts):
    """Add up every outcome of a draw: each grown subgraph has exactly one."""
    return (
        counts.without_path_back
        + counts.outside_open_ranges
        + counts.duplicates
        + counts.kept
        + sum(counts.skipped.values())
    )


def test_a_draw_keeps_the_asked_subgraphs_and_counts_every_grown_one():
    core = find_components(make_random_graph(1, 60, 240))[0]
    plan = DrawPlan(((6, 9), (10, 12)), 2, is_exact=True)
    kept, counts = draw_subgraphs(core, plan, random.Random(3))
    ranges = sorted(subgraph.size_range for subgraph in kept)
    assert ranges == ["10-12"] * 2 + ["6-9"] * 2
    assert counts.kept == 4
    assert count_outcomes(counts) == counts.grown
    for subgraph in kept:
        assert subgraph.is_exact
        assert subgraph.minimum_sets
    # The Core has 60 nodes, so no subgraph can reach 200.
    with pytest.raises(ValueError, match="could not be filled"):
        draw_subgraphs(
            core, DrawPlan(((200, 300),), 1, is_exact=True), random.Random(3)
        )


def test_a_node_set_is_kept_once_however_often_it_is_grown():
    # Two triangles a -> b -> c -> a and a -> d -> e -> a share a. A target
    # of 3 nodes stops at the first path back: from a, b or c it is the
    # triangle abc (the search tries b before d), from d or e it is ade. So
    # the only subgraphs of 3 nodes are {a, b, c} and {a, d, e}: keeping two
    # must give both, whatever is drawn twice on the way.
    pairs = [("a", "b"), ("b", "c"), ("c", "a"), ("a", "d"), ("d", "e"), ("e", "a")]
    core = make_graph(["a", "b", "c", "d", "e"], pairs)
    plan = DrawPlan(((3, 3),), 2, is_exact=True)
    for seed in range(10):
        kept, counts = draw_subgraphs(core, plan, random.Random(seed))
        assert sorted(subgraph.node_numbers for subgraph in kept) == [
            (0, 1, 2),
            (0, 3, 4),
        ]
        assert count_outcomes(counts) == counts.grown


def test_several_workers_give_the_same_estimated_shares_as_one():
    # Estimated shares use seeds by role; a short run is enough to compare.
    core = find_components(make_random_graph(1, 60, 240))[0]
    kept, _ = draw_subgraphs(
        core, DrawPlan(((6, 9),), 2, is_exact=False), random.Random(3)
    )
    settings = EstimateSettings(
        burn_in_sweeps=2,
        sweeps_between_snapshots=1,
        snapshots_per_chain=8,
        draw_count=16,
    )
    alone = find_all_shares(core, kept, 5, 1, settings)
    shared = find_all_shares(core, kept, 5, 2, settings)
    assert alone == shared
    other_seed = find_all_shares(core, kept, 6, 1, settings)
    assert other_seed != alone


# --- records and their summaries -------------------------------------------------


def test_mutual_pairs_and_out_degree_groups():
    # In the star every node lies in a mutual pair; in a triangle none does.
    star = index_graph(make_star())
    assert has_mutual_pair(star.out_neighbors, 1)
    triangle = index_graph(
        make_graph(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    )
    assert not has_mutual_pair(triangle.out_neighbors, 0)
    assert [name_out_degree_group(degree) for degree in (1, 2, 3, 7)] == [
        "1",
        "2",
        "3_or_more",
        "3_or_more",
    ]
    with pytest.raises(ValueError, match="out-degree of 0"):
        name_out_degree_group(0)


def make_record(minimum_set_count, correlation):
    """Make a subgraph record whose agreement is the same for every kind."""
    agreement = SubgraphAgreement(correlation, 0.1, 1.0)
    agreements = dict.fromkeys(("penalty_8", "penalty_16", "random_order"), agreement)
    return SubgraphRecord("6-9", 0, 6, 8, minimum_set_count, 2, agreements)


def test_subgraphs_with_several_minimum_sets_are_summarized_again():
    # Range 6-9: correlations 0.2 (one minimum set) and 0.8 (two sets). All:
    # median 0.5; several sets: only 0.8. Range 10-12 has one subgraph with
    # one set, so it has no second summary.
    records = [make_record(1, 0.2), make_record(2, 0.8)]
    other = SubgraphRecord("10-12", 0, 10, 14, 1, 3, records[0].agreements)
    rows = summarize_subgraphs([*records, other], ["6-9", "10-12"])
    subsets = [(row.size_range, row.kind, row.subset) for row in rows]
    assert subsets[:2] == [
        ("6-9", "penalty_8", "all"),
        ("6-9", "penalty_8", "several_minimum_sets"),
    ]
    assert ("10-12", "penalty_8", "several_minimum_sets") not in subsets
    assert rows[0].summary.median_correlation == pytest.approx(0.5, abs=1e-12)
    assert rows[1].summary.median_correlation == pytest.approx(0.8, abs=1e-12)
    assert rows[1].summary.subgraph_count == 1


def make_node(lemma, pos, out_degree, *, is_in_mutual_pair, difference):
    """Make a node record whose shares are its minimum-set share plus difference."""
    shares = dict.fromkeys(
        ("penalty_8", "penalty_16", "random_order"), 0.5 + difference
    )
    return NodeRecord(
        "6-9", 0, Node(lemma, pos), out_degree, is_in_mutual_pair, 0.5, shares
    )


def test_differences_are_grouped_by_hand():
    # Differences: a (n, out-degree 1, pair) +0.1; b (n, 2, pair) -0.1;
    # c (v, 4, no pair) +0.3. Out-degree groups 1: +0.1, 2: -0.1,
    # 3_or_more: +0.3; parts of speech n: 0, v: +0.3; mutual pair yes: 0,
    # no: +0.3.
    nodes = [
        make_node("a", "n", 1, is_in_mutual_pair=True, difference=0.1),
        make_node("b", "n", 2, is_in_mutual_pair=True, difference=-0.1),
        make_node("c", "v", 4, is_in_mutual_pair=False, difference=0.3),
    ]
    rows = group_differences(nodes, ["6-9", "10-12"])
    means = {}
    for row in rows:
        if row.kind == "penalty_8":
            means[(row.grouping, row.group)] = (row.node_count, row.mean_difference)
    assert set(means) == {
        ("out_degree_in_subgraph", "1"),
        ("out_degree_in_subgraph", "2"),
        ("out_degree_in_subgraph", "3_or_more"),
        ("part_of_speech", "n"),
        ("part_of_speech", "v"),
        ("mutual_pair", "no"),
        ("mutual_pair", "yes"),
    }
    assert means[("out_degree_in_subgraph", "3_or_more")] == (
        1,
        pytest.approx(0.3, abs=1e-12),
    )
    assert means[("part_of_speech", "n")] == (2, pytest.approx(0.0, abs=1e-12))
    assert means[("mutual_pair", "yes")] == (2, pytest.approx(0.0, abs=1e-12))
    assert all(row.size_range == "6-9" for row in rows)


class BrokenSolver:
    """Stand in for CpSolver: every solve reports a model CP-SAT finds invalid."""

    def solve(self, model):
        """Report MODEL_INVALID, as only a broken model would."""
        assert model is not None
        return cp_model.MODEL_INVALID

    def status_name(self, status):
        """Name the status as CP-SAT does."""
        assert status == cp_model.MODEL_INVALID
        return "MODEL_INVALID"


def test_a_status_only_a_broken_model_gives_stops_the_listing(monkeypatch):
    triangle = index_graph(
        make_graph(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    )
    monkeypatch.setattr(minimum_sets, "_make_solver", BrokenSolver)
    with pytest.raises(ValueError, match="MODEL_INVALID"):
        list_minimum_sets_with_cp_sat(triangle)
