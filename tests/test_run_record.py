"""Tests for common/run_record.py: what a run record holds and where it goes.

The expected contents follow the module's docstrings.
"""

import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from defgraph.common.run_record import (
    RECORDED_PACKAGES,
    current_commit,
    get_run_record_path,
    now,
    remove_step_number,
    write_run_record,
)

REPOSITORY = Path(__file__).resolve().parent.parent


def test_the_record_holds_the_run_and_is_named_after_the_script():
    started_at = now()
    with tempfile.TemporaryDirectory() as folder:
        out_dir = Path(folder) / "graph"
        options = {"seed": 7, "processed_dir": Path("data/processed")}
        path = write_run_record(out_dir, options, started_at)

        script = Path(sys.argv[0]).resolve()
        assert path == out_dir / f"{script.stem}.run.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        leftovers = [p.name for p in out_dir.iterdir() if p != path]

    assert leftovers == []  # no half-written file is left behind
    assert record["script"] == script.name
    # Options are kept as text, sorted by name.
    assert record["options"] == {"processed_dir": "data/processed", "seed": "7"}
    assert sorted(record["packages"]) == sorted(RECORDED_PACKAGES)
    assert record["started_at"] == started_at
    assert record["inputs"] == {}  # none were given
    # The platform: the system as sys.platform names it, the processor type
    # and the C library.
    assert sorted(record["platform"]) == ["libc", "machine", "system"]
    assert record["platform"]["system"] == sys.platform
    # The finishing time carries its offset from UTC.
    assert datetime.fromisoformat(record["finished_at"]).utcoffset() is not None


def test_a_record_name_drops_the_step_number_of_its_script():
    # Expected values from the remove_step_number docstring: the digits and
    # the "_" after them go; any other name stays as it is.
    assert remove_step_number("02_build_graph") == "build_graph"
    assert remove_step_number("10_compare_mutual_pairs") == "compare_mutual_pairs"
    assert remove_step_number("build_graph") == "build_graph"
    assert remove_step_number("v2_build_graph") == "v2_build_graph"
    assert remove_step_number("02build_graph") == "02build_graph"
    assert remove_step_number("02_") == "02_"


def test_the_record_keeps_the_sha256_of_each_input_sorted_by_path():
    first_sha256, second_sha256 = "a" * 64, "b" * 64
    inputs = {
        "pwn/all/L0/nodes.tsv": second_sha256,
        "jwn/all/L0/edges.tsv": first_sha256,
    }
    with tempfile.TemporaryDirectory() as folder:
        out_dir = Path(folder)
        path = write_run_record(out_dir, {}, now(), inputs)
        assert path == get_run_record_path(out_dir)
        record = json.loads(path.read_text(encoding="utf-8"))
    assert list(record["inputs"].items()) == [
        ("jwn/all/L0/edges.tsv", first_sha256),
        ("pwn/all/L0/nodes.tsv", second_sha256),
    ]


def test_a_logged_line_is_printed_with_nothing_added():
    code = (
        "import logging\n"
        "from defgraph.common.run_record import start_logging\n"
        "start_logging()\n"
        "logging.info('jwn/L0\\t42')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    # The start_logging docstring: standard output, no time in front.
    assert result.stdout == "jwn/L0\t42\n"
    assert result.stderr == ""


def test_the_commit_is_a_short_hash_marked_when_files_changed():
    commit = current_commit(REPOSITORY)
    assert re.fullmatch(r"[0-9a-f]{7,40}(-dirty)?", commit)


def test_the_commit_is_unknown_outside_a_repository():
    with tempfile.TemporaryDirectory() as folder:
        assert current_commit(Path(folder)) == "unknown"
