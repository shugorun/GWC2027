"""Tests for the checks, shares, seeds, runs and files of src/defgraph/grounding.

Expected values are worked out by hand in the comments, or come from
invariants (a seed depends only on its role; a file read back equals the
array written).
"""

from fractions import Fraction

import numpy as np
import pytest

from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node
from defgraph.grounding import runs
from defgraph.grounding.chain_checks import (
    DRIFT_LIMIT,
    CheckResult,
    check_drift,
    check_shares,
    divide,
    find_between_start_ratio,
    find_far_chain_ratios,
    find_half_difference,
)
from defgraph.grounding.chains import ChainRun, ChainSettings
from defgraph.grounding.checks import GroundingSetError
from defgraph.grounding.grounding_io import (
    clear_old_outputs,
    format_number,
    write_snapshots,
)
from defgraph.grounding.runs import (
    check_batch_settings,
    choose_snapshot_count,
    draw_random_order_groups,
    estimate_core_by_chains,
    find_exact_component_shares,
    list_chain_starts,
    run_chains,
)
from defgraph.grounding.seeds import derive_seed
from defgraph.grounding.shares import (
    estimate_shares,
    find_batch_shares,
    find_run_shares,
)

GRAPH_ID = GraphId("pwn", "all", "L1")


def make_run(sizes_before, sizes_after, in_set_rows):
    """Make a ChainRun from sizes and rows of in-set flags."""
    snapshots = np.packbits(np.array(in_set_rows, dtype=np.uint8), axis=1)
    return ChainRun(
        snapshots,
        np.array(sizes_before, dtype=np.int64),
        np.array(sizes_after, dtype=np.int64),
    )


# --- checks ------------------------------------------------------------------


def test_half_difference_by_hand():
    # 40 sizes: the first 20 are 5, the last 20 alternate 6 and 8, so every
    # second-half batch mean (one size each) is 6 or 8: mean 7, sample
    # variance 20/19; first half variance 0. Difference 2, error
    # sqrt((20/19) / 20) = sqrt(1/19).
    sizes = np.array([5] * 20 + [6, 8] * 10)
    difference, error = find_half_difference(sizes)
    assert difference == pytest.approx(2.0, abs=1e-12)
    assert error == pytest.approx((1 / 19) ** 0.5, abs=1e-12)
    with pytest.raises(ValueError, match="batches"):
        find_half_difference(np.array([1] * 30))


def test_divide_decides_a_zero_denominator():
    assert divide(3.0, 2.0) == pytest.approx(1.5, abs=1e-12)
    assert divide(0.0, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert divide(2.0, 0.0) == float("inf")
    assert divide(-2.0, 0.0) == float("-inf")


def test_drift_flags_a_chain_that_moves_and_passes_one_that_does_not():
    flat = make_run([10] * 40, [5] * 40, [[1, 0]] * 40)
    rising = make_run([10] * 20 + [20] * 20, [5] * 40, [[1, 0]] * 40)
    results = check_drift([flat, flat])
    assert not any(result.is_flagged for result in results)
    results = check_drift([flat, rising])
    flagged = [(r.check, r.chain) for r in results if r.is_flagged]
    assert ("drift_before_pruning", "1") in flagged
    assert all(r.limit == DRIFT_LIMIT for r in results)


def test_between_start_ratio_by_hand():
    # Two ways to start, two chains each. Chains of the same way are equal,
    # so the ratio is a positive number over 0: infinity, which flags.
    shares = np.array([[0.1, 0.5], [0.1, 0.5], [0.3, 0.5], [0.3, 0.5]])
    starts = ["a", "a", "b", "b"]
    assert find_between_start_ratio(shares, starts) == float("inf")
    # Chains that differ only within a way: each same-way pair differs by
    # 0.2 in one of two nodes, a mean squared difference of 0.04 / 2 = 0.02;
    # of the four other pairs, two differ the same way and two not at all,
    # a mean of 0.01. The ratio is 0.01 / 0.02 = 0.5.
    shares = np.array([[0.1, 0.5], [0.3, 0.5], [0.1, 0.5], [0.3, 0.5]])
    ratio = find_between_start_ratio(shares, ["a", "a", "b", "b"])
    assert ratio == pytest.approx(0.5, abs=1e-12)


def test_between_start_ratio_flags_above_its_limit_and_not_below():
    # Flagged: chains of different ways differ by 0.2 in one node, chains of
    # the same way by 0.02, so the ratio is far above 1.1. Not flagged: the
    # ratio 0.5 worked out in test_between_start_ratio_by_hand.
    apart = np.array([[0.1, 0.5], [0.12, 0.5], [0.3, 0.5], [0.32, 0.5]])
    results = check_shares(apart, ["a", "a", "b", "b"])
    ratio_flags = [r.is_flagged for r in results if r.check == "between_start_ratio"]
    assert ratio_flags == [True]
    close = np.array([[0.1, 0.5], [0.3, 0.5], [0.1, 0.5], [0.3, 0.5]])
    results = check_shares(close, ["a", "a", "b", "b"])
    ratio_flags = [r.is_flagged for r in results if r.check == "between_start_ratio"]
    assert ratio_flags == [False]


def test_drift_over_all_chains_flags_a_shared_slow_drift():
    # Each chain's sizes alternate 0 and 100 in the first half and 10 and 110
    # (or 11 and 111) in the second: a rise of 10 or 11 against a spread of
    # about 16 within the chain, so no chain flags alone (about 0.6). Over 8
    # chains the rises 10 and 11 have mean 10.5 and an error of about 0.19,
    # so the check of all chains flags.
    chains = []
    for chain in range(8):
        rise = 10 + chain % 2
        sizes = [0, 100] * 10 + [rise, 100 + rise] * 10
        chains.append(make_run(sizes, sizes, [[1, 0]] * 40))
    results = check_drift(chains)
    for result in results:
        assert result.is_flagged == (result.chain == "all")


def test_far_chain_ratio_flags_the_one_chain_far_from_the_others():
    shares = np.array([[0.2, 0.2], [0.21, 0.2], [0.2, 0.21], [0.6, 0.2]])
    ratios = find_far_chain_ratios(shares)
    assert ratios.index(max(ratios)) == 3
    results = check_shares(shares, ["a", "a", "b", "b"])
    flagged = [(r.check, r.chain) for r in results if r.is_flagged]
    assert ("far_chain_ratio", "3") in flagged
    assert ("far_chain_ratio", "0") not in flagged


# --- shares ------------------------------------------------------------------


def test_batch_shares_and_their_error_by_hand():
    # One run, two batches of two snapshots: node 0 is in 2 then 0 of them
    # (batch means 1 and 0), node 1 in 1 and 1 (means 0.5 and 0.5).
    run = make_run([2] * 4, [1] * 4, [[1, 0], [1, 1], [0, 0], [0, 1]])
    batches = find_batch_shares([run], 2, 2)
    assert batches.tolist() == [[1.0, 0.5], [0.0, 0.5]]
    estimate = estimate_shares(batches)
    assert estimate.shares.tolist() == [0.5, 0.5]
    # Sample sd of 1 and 0 is sqrt(1/2); over sqrt(2) batches: 0.5.
    assert estimate.errors[0] == pytest.approx(0.5, abs=1e-12)
    assert estimate.errors[1] == pytest.approx(0.0, abs=1e-12)
    assert find_run_shares([run], 2).tolist() == [[0.5, 0.5]]
    with pytest.raises(ValueError, match="batches"):
        find_batch_shares([run], 2, 3)


# --- seeds and runs ------------------------------------------------------------


def test_seeds_depend_only_on_their_role():
    first = derive_seed(7, ("jwn/all/L1", "penalty_8", "chain", 3, "attempt", 1))
    again = derive_seed(7, ("jwn/all/L1", "penalty_8", "chain", 3, "attempt", 1))
    assert first == again
    assert 0 <= first < 2**63
    others = {
        derive_seed(7, ("jwn/all/L1", "penalty_8", "chain", 4, "attempt", 1)),
        derive_seed(7, ("jwn/all/L1", "penalty_8", "chain", "3", "attempt", 1)),
        derive_seed(8, ("jwn/all/L1", "penalty_8", "chain", 3, "attempt", 1)),
        derive_seed(7, ("jwn/all/L1", "penalty_8", "chain", 3, "attempt", 2)),
    }
    assert first not in others
    assert len(others) == 4


def test_two_chains_start_each_way_in_chain_order():
    assert list_chain_starts() == [
        "all_nodes",
        "all_nodes",
        "random_order",
        "random_order",
        "low_degree_first",
        "low_degree_first",
        "high_degree_first",
        "high_degree_first",
    ]


def test_draws_must_split_into_eight_equal_groups():
    nodes = (Node("a", "n"), Node("b", "n"))
    edges = (Edge(nodes[0], nodes[1]), Edge(nodes[1], nodes[0]))
    pair = index_graph(DefinitionGraph(GRAPH_ID, nodes, edges))
    seeds = list(range(8))
    with pytest.raises(ValueError, match="equal groups"):
        draw_random_order_groups(pair, 12, seeds, 1)
    groups = draw_random_order_groups(pair, 16, seeds, 1)
    assert len(groups) == 8
    assert all(group.snapshots.shape[0] == 2 for group in groups)


def test_exact_component_shares_of_a_mutual_pair_and_a_star():
    # A mutual pair: one node of it is in every minimal set, by symmetry
    # 1/2 each. A star of a center and two leaves at penalty 8: a leaf's
    # share is (8 + 1/3) / (8 + 9^2) = 25/267 (test_grounding_exact.py).
    pair_nodes = (Node("a", "n"), Node("b", "n"))
    pair = DefinitionGraph(
        GRAPH_ID,
        pair_nodes,
        (Edge(pair_nodes[0], pair_nodes[1]), Edge(pair_nodes[1], pair_nodes[0])),
    )
    star_nodes = (Node("c", "n"), Node("l1", "n"), Node("l2", "n"))
    pairs = sorted([(0, 1), (1, 0), (0, 2), (2, 0)])
    star_edges = tuple(Edge(star_nodes[s], star_nodes[t]) for s, t in pairs)
    star = DefinitionGraph(GRAPH_ID, star_nodes, star_edges)
    shares = find_exact_component_shares((pair, star), 8)
    assert shares[pair_nodes[0]] == Fraction(1, 2)
    assert shares[star_nodes[1]] == Fraction(25, 267)
    assert shares[star_nodes[0]] == 1 - Fraction(25, 267)


def broken_set_probabilities(component, size_penalty):
    """Stand in for find_set_probabilities: a mutual pair with both nodes in the set."""
    assert len(component.nodes) == 2
    assert size_penalty == 8
    return {0b11: Fraction(1)}


def test_exact_component_shares_are_checked_before_they_are_used(monkeypatch):
    # With both nodes of a mutual pair in the set, either one could leave
    # it and no cycle would remain: the set is not minimal, so the
    # independent check must refuse it before any share is computed.
    monkeypatch.setattr(runs, "find_set_probabilities", broken_set_probabilities)
    nodes = (Node("a", "n"), Node("b", "n"))
    pair = DefinitionGraph(
        GRAPH_ID, nodes, (Edge(nodes[0], nodes[1]), Edge(nodes[1], nodes[0]))
    )
    with pytest.raises(GroundingSetError, match="redundant"):
        find_exact_component_shares((pair,), 8)


# --- files ---------------------------------------------------------------------


def test_snapshots_are_read_back_as_written(tmp_path):
    snapshots = np.packbits(np.array([[1, 0, 1], [0, 1, 1]], dtype=np.uint8), axis=1)
    path = write_snapshots(tmp_path / "out", 1, 3, snapshots)
    assert path.name == "core_snapshots_attempt1_chain3.npy"
    assert np.load(path, allow_pickle=False).tolist() == snapshots.tolist()
    assert format_number(Fraction(2, 3)) == "0.666667"
    assert format_number(float("inf")) == "inf"


class FakeChecks:
    """Stand in for check_chains, giving the same results for every attempt."""

    def __init__(self, results):
        self.results = results

    def __call__(self, found_runs, node_count):
        """Check what the run passes in, and return the fixed results."""
        assert len(found_runs) == 8
        assert node_count == 2
        return self.results


def fake_runs(core, settings, seeds, worker_count):
    """Return 8 empty runs of the asked length, in place of real chains."""
    assert worker_count == 1
    node_count = len(core.nodes)
    empty_runs = []
    for _ in seeds:
        rows = np.zeros((settings.snapshot_count, node_count), dtype=np.uint8)
        sizes = [0] * settings.snapshot_count
        empty_runs.append(make_run(sizes, sizes, rows))
    return empty_runs


@pytest.mark.parametrize(
    ("is_flagged", "may_repeat", "expected_lengths"),
    [(True, True, [40, 80]), (True, False, [40]), (False, True, [40])],
)
def test_a_flagged_run_is_repeated_once_with_doubled_lengths(
    monkeypatch, is_flagged, may_repeat, expected_lengths
):
    # The checks are replaced by one result that flags or not, and the
    # chains by empty runs, so that only the repeat rule is tested.
    flag = CheckResult("drift_after_pruning", "all", 5.0, DRIFT_LIMIT, is_flagged)
    monkeypatch.setattr(runs, "check_chains", FakeChecks([flag]))
    monkeypatch.setattr(runs, "run_chains", fake_runs)
    nodes = (Node("a", "n"), Node("b", "n"))
    core = index_graph(
        DefinitionGraph(
            GRAPH_ID, nodes, (Edge(nodes[0], nodes[1]), Edge(nodes[1], nodes[0]))
        )
    )
    settings = ChainSettings(8, 10, 1, 40)
    attempts = estimate_core_by_chains(
        core, settings, (5, "g", "penalty_8"), 1, may_repeat=may_repeat
    )
    lengths = [attempt.runs[0].snapshots.shape[0] for attempt in attempts]
    assert lengths == expected_lengths
    assert [attempt.attempt for attempt in attempts] == list(range(1, len(lengths) + 1))


class RecordedRuns:
    """Stand in for run_chains: give empty runs and remember every call."""

    def __init__(self):
        self.calls = []

    def __call__(self, core, settings, seeds, worker_count):
        """Remember the settings and seeds, and return empty runs."""
        self.calls.append((settings, list(seeds)))
        return fake_runs(core, settings, seeds, worker_count)


def test_the_repeat_doubles_the_burn_in_and_takes_new_seeds(monkeypatch):
    flag = CheckResult("drift_after_pruning", "all", 5.0, DRIFT_LIMIT, is_flagged=True)
    recorded = RecordedRuns()
    monkeypatch.setattr(runs, "check_chains", FakeChecks([flag]))
    monkeypatch.setattr(runs, "run_chains", recorded)
    nodes = (Node("a", "n"), Node("b", "n"))
    core = index_graph(
        DefinitionGraph(
            GRAPH_ID, nodes, (Edge(nodes[0], nodes[1]), Edge(nodes[1], nodes[0]))
        )
    )
    settings = ChainSettings(8, 10, 1, 40)
    estimate_core_by_chains(core, settings, (5, "g", "penalty_8"), 1, may_repeat=True)
    (first_settings, first_seeds), (second_settings, second_seeds) = recorded.calls
    assert (first_settings.burn_in_sweeps, second_settings.burn_in_sweeps) == (10, 20)
    assert (first_settings.snapshot_count, second_settings.snapshot_count) == (40, 80)
    assert set(first_seeds).isdisjoint(second_seeds)
    assert len(set(first_seeds)) == 8


def make_triangle():
    """Make three nodes that all define each other (six edges)."""
    nodes = (Node("a", "n"), Node("b", "n"), Node("c", "n"))
    edges = []
    for source in range(3):
        for target in range(3):
            if source != target:
                edges.append(Edge(nodes[source], nodes[target]))
    return index_graph(DefinitionGraph(GRAPH_ID, nodes, tuple(edges)))


def test_several_workers_give_the_same_runs_as_one():
    triangle = make_triangle()
    settings = ChainSettings(8, 2, 1, 8)
    seeds = list(range(100, 108))
    alone = run_chains(triangle, settings, seeds, 1)
    shared = run_chains(triangle, settings, seeds, 2)
    for first, second in zip(alone, shared, strict=True):
        assert first.snapshots.tolist() == second.snapshots.tolist()
    alone = draw_random_order_groups(triangle, 16, seeds, 1)
    shared = draw_random_order_groups(triangle, 16, seeds, 2)
    for first, second in zip(alone, shared, strict=True):
        assert first.snapshots.tolist() == second.snapshots.tolist()


def test_snapshot_count_comes_from_the_defaults_unless_given():
    # 3000 and 6000 are the numbers of docs/grounding.md §2.
    assert choose_snapshot_count(8, None) == 3000
    assert choose_snapshot_count(16, None) == 6000
    assert choose_snapshot_count(16, 40) == 40
    with pytest.raises(ValueError, match="size penalty 4"):
        choose_snapshot_count(4, None)


def test_batch_settings_are_refused_before_any_run():
    # 40 batches: 3000 / 40 = 75 and 10000 / 40 = 250; 3010 and 10010 leave 10.
    # 40 is the smallest count that puts one item in every batch; 0 and -40
    # are multiples of 40 too, but leave every batch empty.
    for count in [3000, 40]:
        check_batch_settings(count, None)
    for count in [10000, 40]:
        check_batch_settings(None, count)
    for count in [3010, 0, -40]:
        with pytest.raises(ValueError, match="snapshots"):
            check_batch_settings(count, None)
    for count in [10010, 0, -40]:
        with pytest.raises(ValueError, match="draws"):
            check_batch_settings(None, count)


def test_old_snapshots_and_partial_files_are_cleared(tmp_path):
    # Two snapshot files and one partial file are old: 3. shares.tsv stays.
    out_dir = tmp_path / "penalty_8"
    out_dir.mkdir()
    for name in [
        "core_snapshots_attempt1_chain0.npy",
        "core_snapshots_attempt2_chain7.npy",
        "shares.tsv.partial",
        "shares.tsv",
    ]:
        (out_dir / name).write_bytes(b"old")
    assert clear_old_outputs(out_dir) == 3
    assert sorted(path.name for path in out_dir.iterdir()) == ["shares.tsv"]
    assert clear_old_outputs(tmp_path / "missing") == 0
