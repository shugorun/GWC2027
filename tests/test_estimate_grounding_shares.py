"""Tests for scripts/grounding/01_estimate_grounding_shares.py.

The script runs on the sample graph pwn/all/L0 (tests/graph_sample), whose
components were worked out by hand in test_components.py: a Core of three
nodes that all define each other (six edges), and two mutual pairs. By
symmetry, each node of a mutual pair is in the set with probability 1/2,
and each node of the Core with probability 2/3, since its minimal
grounding sets are the three pairs of its nodes.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from defgraph.common.file_io import read_tsv

REPOSITORY = Path(__file__).resolve().parent.parent
SCRIPT = REPOSITORY / "scripts" / "grounding" / "01_estimate_grounding_shares.py"
SAMPLE_DIR = Path(__file__).resolve().parent / "graph_sample"
SHARES_HEADER = ("component", "lemma", "pos", "share", "monte_carlo_error")
SMALL_RUN = [
    "--seed",
    "5",
    "--burn-in-sweeps",
    "2",
    "--sweeps-between-snapshots",
    "1",
    "--snapshots-per-chain",
    "200",
    "--draw-count",
    "1600",
    "--workers",
    "1",
]


def run_script(results_dir, share_options, hash_seed="0", extra=()):
    """Run the script on pwn/all/L0 in its own process; return what it logged."""
    environment = dict(os.environ, PYTHONHASHSEED=hash_seed)
    command = [sys.executable, str(SCRIPT), "--graph", "pwn/all/L0", *share_options]
    command += [*SMALL_RUN, *extra, "--processed-dir", str(SAMPLE_DIR)]
    command += ["--results-dir", str(results_dir)]
    result = subprocess.run(
        command, capture_output=True, text=True, check=True, env=environment
    )
    return result.stdout


def read_shares(out_dir):
    """Return shares.tsv as (component, lemma, pos, share, error) rows."""
    rows = []
    for values in read_tsv(out_dir / "shares.tsv", SHARES_HEADER):
        rows.append(
            (int(values[0]), values[1], values[2], float(values[3]), float(values[4]))
        )
    return rows


@pytest.mark.parametrize(
    ("share_options", "folder"),
    [(["--size-penalty", "8"], "penalty_8"), (["--random-order"], "random_order")],
)
def test_the_shares_of_the_sample_graph_match_the_hand_values(
    tmp_path, share_options, folder
):
    run_script(tmp_path, share_options, extra=["--no-repeat"])
    out_dir = tmp_path / "grounding" / "pwn" / "all" / "L0" / folder
    rows = read_shares(out_dir)
    assert [(row[0], row[1], row[2]) for row in rows] == [
        (0, "animal", "n"),
        (0, "thing", "n"),
        (0, "move", "v"),
        (1, "bark", "n"),
        (1, "tree", "n"),
        (2, "dog", "n"),
        (2, "bark", "v"),
    ]
    for component, _, _, share, error in rows:
        if component == 0:
            assert share == pytest.approx(2 / 3, abs=4 * error + 0.01)
        else:
            assert share == pytest.approx(0.5, abs=1e-12)
            assert error == pytest.approx(0.0, abs=1e-12)
    snapshots = np.load(
        out_dir / "core_snapshots_attempt1_chain0.npy", allow_pickle=False
    )
    assert snapshots.dtype == np.uint8
    in_set = np.unpackbits(snapshots, axis=1)[:, :3]
    assert set(in_set.sum(axis=1).tolist()) == {2}


def test_the_same_seed_gives_the_same_bytes_whatever_the_hash_seed(tmp_path):
    # Two separate processes, so that set and dict orders really differ.
    for hash_seed in ["0", "12345"]:
        run_script(tmp_path / hash_seed, ["--size-penalty", "8"], hash_seed)
    first_dir = tmp_path / "0" / "grounding" / "pwn" / "all" / "L0" / "penalty_8"
    second_dir = tmp_path / "12345" / "grounding" / "pwn" / "all" / "L0" / "penalty_8"
    names = sorted(path.name for path in first_dir.iterdir() if path.suffix != ".json")
    assert "shares.tsv" in names
    assert "checks.tsv" in names
    for name in names:
        assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes()


PENALTY_8 = (["--size-penalty", "8"], "penalty_8")
RANDOM_ORDER = (["--random-order"], "random_order")


@pytest.mark.parametrize(
    ("share", "bad_options", "message"),
    [
        (PENALTY_8, ["--snapshots-per-chain", "210"], "210 snapshots do not make"),
        (PENALTY_8, ["--burn-in-sweeps", "0"], "--burn-in-sweeps: must be at"),
        (PENALTY_8, ["--workers", "0"], "--workers: must be at least 1"),
        (RANDOM_ORDER, ["--draw-count", "1610"], "1610 draws do not make"),
        (RANDOM_ORDER, ["--draw-count", "0"], "--draw-count: must be at least"),
    ],
)
def test_a_bad_setting_stops_the_run_before_it_deletes_anything(
    tmp_path, share, bad_options, message
):
    # 210 snapshots and 1610 draws leave 10 over 40 batches; a count of 0
    # is refused when the command line is read. The run must stop before
    # it clears the folder, so the old snapshot file is still there. The
    # other side, a run with good settings that clears the folder, is the
    # test below.
    share_options, folder = share
    out_dir = tmp_path / "grounding" / "pwn" / "all" / "L0" / folder
    out_dir.mkdir(parents=True)
    old_path = out_dir / "core_snapshots_attempt2_chain0.npy"
    old_path.write_bytes(b"old")
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_script(tmp_path, share_options, extra=bad_options)
    assert message in error.value.stderr
    assert old_path.read_bytes() == b"old"


def test_a_run_leaves_no_snapshots_of_an_earlier_run(tmp_path):
    # An earlier run that was repeated left the 8 snapshot files of attempt
    # 2 and one partial file; a run without a repeat must remove all 9 and
    # write only its own attempt 1.
    out_dir = tmp_path / "grounding" / "pwn" / "all" / "L0" / "penalty_8"
    out_dir.mkdir(parents=True)
    for chain in range(8):
        (out_dir / f"core_snapshots_attempt2_chain{chain}.npy").write_bytes(b"old")
    (out_dir / "shares.tsv.partial").write_bytes(b"old")
    logged = run_script(tmp_path, ["--size-penalty", "8"], extra=["--no-repeat"])
    assert "removed_old_file_count\t9" in logged
    names = sorted(path.name for path in out_dir.glob("core_snapshots_*"))
    expected = []
    for chain in range(8):
        expected.append(f"core_snapshots_attempt1_chain{chain}.npy")
    assert names == expected
    assert not (out_dir / "shares.tsv.partial").exists()
